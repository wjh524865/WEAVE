from __future__ import annotations

import csv
from pathlib import Path
import struct
import tempfile
import unittest

from weave.cluster.binary_burst import (
    BINARY_BURST_HEADER,
    BINARY_BURST_MAGIC,
    BINARY_BURST_RECORD,
    BinaryBurstReader,
)
from weave.cluster.catalog import BLOCKS_PER_GIB, GlobalTraceCatalog
from weave.cluster.native_route import NativeGlobalTraceRouter, DEFAULT_NATIVE_ROUTER_BINARY
from weave.cluster.state import ClusterState
from weave.cluster.temporal_load import (
    HostWriteBurstTracker,
    SSDHostWriteWindowTracker,
)
from weave.placement.model import SSDDeviceSpec
from weave.trace.global_trace import build_global_trace
from weave.trace.global_trace.format import parse_timestamp_us


_EVENT_RECORD = struct.Struct("<B3xIQQ")


def _read_events(path: Path) -> list[tuple[int, int, int, int]]:
    payload = path.read_bytes()
    if payload[:8] != b"WASPSEV2":
        raise AssertionError("invalid event header")
    records = payload[8:]
    if len(records) % _EVENT_RECORD.size:
        raise AssertionError("truncated event record")
    return [
        _EVENT_RECORD.unpack_from(records, offset)
        for offset in range(0, len(records), _EVENT_RECORD.size)
    ]


class NativeClusterRouteTests(unittest.TestCase):
    def test_binary_burst_reader_aggregates_only_the_requested_range_and_keys(self):
        with tempfile.TemporaryDirectory(prefix="binary-burst-reader-test-") as raw:
            path = Path(raw) / "burst.bin"
            rows = (
                (0, 1, 0, 2, 3),
                (10, 1, 0, 4, 5),
                (10, 2, 0, 6, 7),
                (20, 1, 0, 8, 9),
                (30, 1, 0, 10, 11),
            )
            with path.open("wb") as handle:
                handle.write(BINARY_BURST_HEADER.pack(
                    BINARY_BURST_MAGIC,
                    BINARY_BURST_RECORD.size,
                    len(rows),
                    0,
                ))
                for row in rows:
                    handle.write(BINARY_BURST_RECORD.pack(*row))
            result = BinaryBurstReader(path).aggregate(
                {(1, 0): "a", (2, 0): "b", (3, 0): "inactive"},
                start_timestamp_us=10,
                end_timestamp_us=30,
                progress_every_rows=0,
                chunk_rows=2,
            )
        self.assertEqual(3, result.scan.rows_scanned)
        self.assertEqual(18, result.scan.host_requests)
        self.assertEqual(21, result.scan.write_blocks)
        self.assertEqual(3, result.matched_rows)
        self.assertEqual(
            {(1, 0): 12, (2, 0): 6, (3, 0): 0},
            result.host_requests_by_key,
        )
        self.assertEqual(
            {(1, 0): 14, (2, 0): 7, (3, 0): 0},
            result.write_blocks_by_key,
        )

    def test_frozen_partial_mapping_drops_unselected_segments_without_admission(self):
        binary = DEFAULT_NATIVE_ROUTER_BINARY
        if not binary.is_file():
            self.skipTest("native global trace router has not been built")
        with tempfile.TemporaryDirectory(prefix="native-frozen-route-test-") as raw:
            root = Path(raw)
            trace_dir = root / "raw"
            trace_dir.mkdir()
            catalog_path = trace_dir / "volume_describe.csv"
            with catalog_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("volume_id", "DiskSize(GB)"),
                )
                writer.writeheader()
                writer.writerow({"volume_id": "v0", "DiskSize(GB)": 2})
                writer.writerow({"volume_id": "v1", "DiskSize(GB)": 2})
            rows = {
                "v0": (
                    ("2026-01-01 00:00:01.000000", 0),
                    ("2026-01-01 00:00:02.000000", 2048),
                ),
                "v1": (("2026-01-01 00:00:03.000000", 0),),
            }
            for volume_id, records in rows.items():
                with (trace_dir / f"{volume_id}.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=("timestamp", "disk", "lba", "length", "primitive"),
                    )
                    writer.writeheader()
                    for timestamp, lba in records:
                        writer.writerow({
                            "timestamp": timestamp,
                            "disk": volume_id,
                            "lba": lba,
                            "length": 8,
                            "primitive": "1/write",
                        })
            artifacts = build_global_trace(
                catalog_path=catalog_path,
                trace_dir=trace_dir,
                output_path=root / "all.trace",
            )
            catalog = GlobalTraceCatalog.load(
                artifacts.manifest_path,
                segment_size_gb=1,
                trace_path=artifacts.trace_path,
            )
            devices = (
                SSDDeviceSpec(0, 4 * BLOCKS_PER_GIB, None),
                SSDDeviceSpec(1, 4 * BLOCKS_PER_GIB, None),
            )
            start = parse_timestamp_us("2026-01-01 00:00:00", label="test start")
            router = NativeGlobalTraceRouter(
                binary=binary,
                progress_every_records=0,
                binary_trace_cache=root / "all.trace.binary-v1",
            )
            temporal = SSDHostWriteWindowTracker(
                ssd_ids=(0, 1),
                bucket_seconds=2,
                start_timestamp_us=start,
                callback=lambda _window: None,
            )
            cache_epoch = root / "cache-epoch"
            cache_epoch.mkdir()
            router.route_epoch(
                trace_path=artifacts.trace_path,
                catalog=catalog,
                state=ClusterState(devices, {}, {}),
                devices=devices,
                admission_cursor=0,
                epoch_directory=cache_epoch,
                start_timestamp_us=start,
                end_timestamp_us=start + 5_000_000,
                emit_events=False,
                burst_tracker=HostWriteBurstTracker(
                    bucket_seconds=2,
                    lookback_seconds=10,
                ),
                temporal_load_tracker=temporal,
            )
            selected = catalog.volumes[0].segment_id(0)
            result = router.route_frozen_mapping(
                trace_path=artifacts.trace_path,
                catalog=catalog,
                mapping={selected: 1},
                ssd_ids=(0, 1),
                stage_directory=root / "frozen",
                start_timestamp_us=start,
                end_timestamp_us=start + 5_000_000,
            )
            self.assertEqual(result.request_records, 1)
            self.assertEqual(result.host_write_blocks, 1)
            self.assertEqual(result.host_write_blocks_by_ssd, {0: 0, 1: 1})
            self.assertEqual(result.host_write_blocks_by_segment, {selected: 1})
            self.assertEqual(set(result.event_paths), {1})
            self.assertEqual(_read_events(result.event_paths[1]), [(1, 0, 0, 1)])
            text_result = NativeGlobalTraceRouter(binary=binary).route_frozen_mapping(
                trace_path=artifacts.trace_path, catalog=catalog, mapping={selected: 1}, ssd_ids=(0, 1),
                stage_directory=root / "frozen-text", start_timestamp_us=start, end_timestamp_us=start + 5_000_000)
            self.assertEqual(text_result.host_write_blocks_by_segment, result.host_write_blocks_by_segment)
            self.assertEqual(text_result.request_records, result.request_records)
            self.assertEqual(text_result.event_paths[1].read_bytes(), result.event_paths[1].read_bytes())
            census = router.route_frozen_mapping(
                trace_path=artifacts.trace_path,
                catalog=catalog,
                mapping={selected: 0},
                ssd_ids=(0,),
                stage_directory=root / "frozen-census",
                start_timestamp_us=start,
                end_timestamp_us=start + 5_000_000,
                emit_events=False,
                emit_timestamps=True,
            )
            self.assertEqual({}, census.event_paths)
            self.assertEqual(1, census.host_write_blocks)
            self.assertEqual({selected: 1}, census.host_write_blocks_by_segment)
            self.assertEqual((root / "frozen-census/ssd-0000.host.events.time").read_bytes()[:8], b"WASPRUT1")
            replicated = router.route_frozen_mapping(
                trace_path=artifacts.trace_path,
                catalog=catalog,
                mapping={selected: (0, 1)},
                ssd_ids=(0, 1),
                stage_directory=root / "frozen-replicated",
                start_timestamp_us=start,
                end_timestamp_us=start + 5_000_000,
                emit_timestamps=True,
            )
            self.assertEqual(1, replicated.host_write_blocks)
            self.assertEqual({0: 1, 1: 1}, replicated.host_write_blocks_by_ssd)
            self.assertEqual({selected: 1}, replicated.host_write_blocks_by_segment)
            self.assertEqual(
                _read_events(replicated.event_paths[0]),
                _read_events(replicated.event_paths[1]),
            )
            self.assertEqual(
                _read_events(replicated.event_paths[1]),
                _read_events(result.event_paths[1]),
            )
            for ssd in (0, 1):
                timed = Path(str(replicated.event_paths[ssd]) + ".time").read_bytes()
                self.assertEqual(timed[:8], b"WASPRUT1")
                self.assertEqual(list(struct.iter_unpack("<4Q", timed[8:])),
                                 [(start + 1_000_000, 0, 0, 1)])
                self.assertEqual(replicated.event_paths[ssd].read_bytes(), result.event_paths[1].read_bytes())
            with self.assertRaises(ValueError):
                router.route_frozen_mapping(
                    trace_path=artifacts.trace_path,
                    catalog=catalog,
                    mapping={selected: (1, 1)},
                    ssd_ids=(0, 1),
                    stage_directory=root / "frozen-duplicate-owner",
                    start_timestamp_us=start,
                    end_timestamp_us=start + 5_000_000,
                )
            self.assertEqual(
                (root / "frozen" / "native-route-admissions.tsv").read_text().splitlines(),
                [
                    "# wasp-cluster-route-admissions-v1",
                    "compact_volume_id\tsegment_index\tssd_id",
                ],
            )

    def test_post_migration_nominal_excess_is_saturated_not_rejected(self):
        """D2 live-safe excess must not become D1 admission headroom."""
        binary = DEFAULT_NATIVE_ROUTER_BINARY
        if not binary.is_file():
            self.skipTest("native global trace router has not been built")
        with tempfile.TemporaryDirectory(prefix="native-route-overfull-test-") as raw:
            root = Path(raw)
            trace_dir = root / "raw"
            trace_dir.mkdir()
            catalog_path = trace_dir / "volume_describe.csv"
            with catalog_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("volume_id", "DiskSize(GB)"),
                )
                writer.writeheader()
                for volume_id in ("v0", "v1", "v2"):
                    writer.writerow({"volume_id": volume_id, "DiskSize(GB)": 1})
            for volume_id, timestamp in (
                ("v0", "2025-12-31 23:59:58.000000"),
                ("v1", "2025-12-31 23:59:59.000000"),
                ("v2", "2026-01-01 00:00:01.000000"),
            ):
                with (trace_dir / f"{volume_id}.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=("timestamp", "disk", "lba", "length", "primitive"),
                    )
                    writer.writeheader()
                    writer.writerow({
                        "timestamp": timestamp,
                        "disk": volume_id,
                        "lba": 0,
                        "length": 8,
                        "primitive": "1/write",
                    })
            artifacts = build_global_trace(
                catalog_path=catalog_path,
                trace_dir=trace_dir,
                output_path=root / "all.trace",
            )
            catalog = GlobalTraceCatalog.load(
                artifacts.manifest_path,
                segment_size_gb=1,
                trace_path=artifacts.trace_path,
            )
            devices = (
                SSDDeviceSpec(0, BLOCKS_PER_GIB, None),
                SSDDeviceSpec(1, BLOCKS_PER_GIB, None),
            )
            existing = tuple(
                catalog.volumes[compact_id].segment_specs()[0]
                for compact_id in (0, 1)
            )
            state = ClusterState(
                devices,
                {segment.stable_id: segment for segment in existing},
                {segment.stable_id: 0 for segment in existing},
            )
            start = parse_timestamp_us(
                "2026-01-01 00:00:00", label="test start"
            )
            temporal = SSDHostWriteWindowTracker(
                ssd_ids=(0, 1),
                bucket_seconds=2,
                start_timestamp_us=start,
                callback=lambda _window: None,
            )
            epoch_dir = root / "epoch"
            epoch_dir.mkdir()
            result = NativeGlobalTraceRouter(
                binary=binary,
                progress_every_records=0,
            ).route_epoch(
                trace_path=artifacts.trace_path,
                catalog=catalog,
                state=state,
                devices=devices,
                admission_cursor=0,
                epoch_directory=epoch_dir,
                start_timestamp_us=start,
                end_timestamp_us=start + 2_000_000,
                emit_events=False,
                burst_tracker=None,
                temporal_load_tracker=temporal,
            )
            temporal.finish(start + 2_000_000)

            self.assertEqual(
                [(item.compact_volume_id, item.assignments)
                 for item in result.admissions],
                [(2, (1,))],
            )
            device_rows = {
                int(fields[1]): tuple(map(int, fields[2:]))
                for line in (epoch_dir / "native-route-input.tsv").read_text().splitlines()
                if (fields := line.split("\t"))[0] == "D"
            }
            self.assertEqual(
                device_rows,
                {
                    0: (2 * BLOCKS_PER_GIB, 2 * BLOCKS_PER_GIB),
                    1: (BLOCKS_PER_GIB, 0),
                },
            )

    def test_native_route_preserves_admission_capacity_and_bucket_semantics(self):
        binary = DEFAULT_NATIVE_ROUTER_BINARY
        if not binary.is_file():
            self.skipTest("native global trace router has not been built")
        with tempfile.TemporaryDirectory(prefix="native-route-test-") as raw:
            root = Path(raw)
            trace_dir = root / "raw"
            trace_dir.mkdir()
            catalog_path = trace_dir / "volume_describe.csv"
            with catalog_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("volume_id", "DiskSize(GB)"),
                )
                writer.writeheader()
                writer.writerow({"volume_id": "v0", "DiskSize(GB)": 1})
                writer.writerow({"volume_id": "v1", "DiskSize(GB)": 1})

            rows = {
                "v0": (
                    ("2026-01-01 00:00:01.000000", 0),
                    ("2026-01-01 00:00:03.000000", 8),
                ),
                # The first physical record must not trigger Volume admission.
                "v1": (
                    ("2026-01-01 00:00:00.000000", 2 * 1024 ** 3 // 512),
                    ("2026-01-01 00:00:02.000000", 0),
                ),
            }
            for volume_id, records in rows.items():
                with (trace_dir / f"{volume_id}.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=(
                            "timestamp", "disk", "lba", "length", "primitive"
                        ),
                    )
                    writer.writeheader()
                    for timestamp, lba in records:
                        writer.writerow({
                            "timestamp": timestamp,
                            "disk": volume_id,
                            "lba": lba,
                            "length": 8,
                            "primitive": "1/write",
                        })
            artifacts = build_global_trace(
                catalog_path=catalog_path,
                trace_dir=trace_dir,
                output_path=root / "all.trace",
            )
            catalog = GlobalTraceCatalog.load(
                artifacts.manifest_path,
                segment_size_gb=1,
                trace_path=artifacts.trace_path,
            )
            devices = (
                SSDDeviceSpec(1, BLOCKS_PER_GIB, None),
                SSDDeviceSpec(0, BLOCKS_PER_GIB, None),
            )
            state = ClusterState(devices, {}, {})
            start = parse_timestamp_us(
                "2026-01-01 00:00:00", label="test start"
            )
            windows = []
            temporal = SSDHostWriteWindowTracker(
                ssd_ids=(0, 1),
                bucket_seconds=2,
                start_timestamp_us=start,
                callback=windows.append,
            )
            burst = HostWriteBurstTracker(
                bucket_seconds=2,
                lookback_seconds=10,
            )
            epoch_dir = root / "epoch"
            epoch_dir.mkdir()
            result = NativeGlobalTraceRouter(
                binary=binary,
                progress_every_records=0,
            ).route_epoch(
                trace_path=artifacts.trace_path,
                catalog=catalog,
                state=state,
                devices=devices,
                admission_cursor=0,
                epoch_directory=epoch_dir,
                start_timestamp_us=start,
                end_timestamp_us=start + 10_000_000,
                emit_events=True,
                burst_tracker=burst,
                temporal_load_tracker=temporal,
            )
            temporal.finish(start + 10_000_000)

            self.assertEqual(result.examined_request_records, 4)
            self.assertEqual(result.request_records, 3)
            self.assertEqual(result.dropped_out_of_capacity_request_records, 1)
            self.assertEqual(result.dropped_out_of_capacity_host_write_blocks, 1)
            self.assertEqual(result.host_write_blocks, 3)
            self.assertEqual(
                [(item.compact_volume_id, item.assignments)
                 for item in result.admissions],
                [(0, (1,)), (1, (0,))],
            )
            self.assertEqual(result.next_admission_cursor, 0)
            self.assertEqual(set(result.event_paths), {0, 1})
            self.assertEqual(
                _read_events(result.event_paths[0]),
                [(1, 1, 0, 1)],
            )
            self.assertEqual(
                _read_events(result.event_paths[1]),
                [(1, 0, 0, 1), (1, 0, 1, 1)],
            )
            self.assertEqual(
                [dict(window.host_write_blocks_by_ssd) for window in windows],
                [
                    {0: 0, 1: 1},
                    {0: 1, 1: 1},
                    {0: 0, 1: 0},
                    {0: 0, 1: 0},
                    {0: 0, 1: 0},
                ],
            )
            self.assertEqual(burst.diagnostics()["observed_host_requests"], 3)
            self.assertEqual(burst.diagnostics()["observed_host_write_blocks"], 3)
            snapshot = burst.snapshot(start + 10_000_000)
            self.assertEqual(snapshot.historical_burst(("v0/seg_000",)), 2.5)
            self.assertEqual(snapshot.historical_burst(("v1/seg_000",)), 5.0)

            binary_windows = []
            binary_temporal = SSDHostWriteWindowTracker(
                ssd_ids=(0, 1),
                bucket_seconds=2,
                start_timestamp_us=start,
                callback=binary_windows.append,
            )
            binary_burst = HostWriteBurstTracker(
                bucket_seconds=2,
                lookback_seconds=10,
            )
            binary_epoch_dir = root / "epoch-binary"
            binary_epoch_dir.mkdir()
            binary_result = NativeGlobalTraceRouter(
                binary=binary,
                progress_every_records=0,
                binary_trace_cache=root / "all.trace.binary-v1",
            ).route_epoch(
                trace_path=artifacts.trace_path,
                catalog=catalog,
                state=ClusterState(devices, {}, {}),
                devices=devices,
                admission_cursor=0,
                epoch_directory=binary_epoch_dir,
                start_timestamp_us=start,
                end_timestamp_us=start + 10_000_000,
                emit_events=True,
                burst_tracker=binary_burst,
                temporal_load_tracker=binary_temporal,
            )
            binary_temporal.finish(start + 10_000_000)

            self.assertEqual(
                {
                    key: value
                    for key, value in result.__dict__.items()
                    if key not in {"event_paths", "native_elapsed_seconds"}
                },
                {
                    key: value
                    for key, value in binary_result.__dict__.items()
                    if key not in {"event_paths", "native_elapsed_seconds"}
                },
            )
            self.assertEqual(
                {
                    ssd_id: _read_events(path)
                    for ssd_id, path in result.event_paths.items()
                },
                {
                    ssd_id: _read_events(path)
                    for ssd_id, path in binary_result.event_paths.items()
                },
            )
            self.assertEqual(
                [dict(window.host_write_blocks_by_ssd) for window in windows],
                [
                    dict(window.host_write_blocks_by_ssd)
                    for window in binary_windows
                ],
            )
            self.assertEqual(
                burst.snapshot(start + 10_000_000),
                binary_burst.snapshot(start + 10_000_000),
            )

    def test_binary_route_uses_precomputed_complete_buckets_and_prefix_cache(self):
        binary = DEFAULT_NATIVE_ROUTER_BINARY
        if not binary.is_file():
            self.skipTest("native global trace router has not been built")
        with tempfile.TemporaryDirectory(prefix="native-partial-buckets-") as raw:
            root = Path(raw)
            trace_dir = root / "raw"
            trace_dir.mkdir()
            catalog_path = trace_dir / "volume_describe.csv"
            with catalog_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=("volume_id", "DiskSize(GB)")
                )
                writer.writeheader()
                writer.writerow({"volume_id": "v0", "DiskSize(GB)": 1})
            offsets = (
                0, 1_000_000, 4_999_999, 5_000_000, 5_000_001,
                9_000_000, 9_000_001, 9_999_999, 10_000_000,
                10_000_001, 14_999_999, 15_000_000, 15_000_001,
                20_000_000, 29_999_999,
            )
            records = [(offset, 1 + index % 3) for index, offset in enumerate(offsets)]
            with (trace_dir / "v0.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=(
                    "timestamp", "disk", "lba", "length", "primitive"
                ))
                writer.writeheader()
                for index, (offset, pages) in enumerate(records):
                    seconds, micros = divmod(offset, 1_000_000)
                    writer.writerow({
                        "timestamp": f"2026-01-01 00:00:{seconds:02d}.{micros:06d}",
                        "disk": "v0", "lba": index * 32,
                        "length": pages * 8, "primitive": "1/write",
                    })
            artifacts = build_global_trace(
                catalog_path=catalog_path, trace_dir=trace_dir,
                output_path=root / "all.trace",
            )
            catalog = GlobalTraceCatalog.load(
                artifacts.manifest_path, segment_size_gb=1,
                trace_path=artifacts.trace_path,
            )
            devices = (SSDDeviceSpec(0, BLOCKS_PER_GIB, None),)
            start = parse_timestamp_us("2026-01-01 00:00:00", label="test start")
            routers = {
                "text": NativeGlobalTraceRouter(binary=binary, progress_every_records=0),
                "binary": NativeGlobalTraceRouter(
                    binary=binary, progress_every_records=0,
                    binary_trace_cache=root / "all.trace.binary-v1",
                ),
            }
            windows = {name: [] for name in ("text", "binary", "restored")}
            temporal = {
                name: SSDHostWriteWindowTracker(
                    ssd_ids=(0,), bucket_seconds=10,
                    start_timestamp_us=start, callback=windows[name].append,
                )
                for name in windows
            }
            bursts = {
                name: HostWriteBurstTracker(bucket_seconds=10, lookback_seconds=30)
                for name in windows
            }
            text_oracle = HostWriteBurstTracker(
                bucket_seconds=10, lookback_seconds=30
            )
            binary_oracle = HostWriteBurstTracker(
                bucket_seconds=10, lookback_seconds=30
            )
            boundaries = (0, 5_000_001, 9_000_001, 15_000_001, 30_000_000)
            for epoch, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
                expected = [(offset, pages) for offset, pages in records if left <= offset < right]
                for offset, pages in expected:
                    text_oracle.observe(
                        segment_id="v0/seg_000",
                        timestamp_us=start + offset,
                        length_4k=pages,
                    )
                contained_left = ((left + 9_999_999) // 10_000_000) * 10_000_000
                contained_right = (right // 10_000_000) * 10_000_000
                contained = [
                    (offset, pages) for offset, pages in records
                    if contained_left <= offset < contained_right
                ]
                for offset, pages in contained:
                    binary_oracle.observe(
                        segment_id="v0/seg_000",
                        timestamp_us=start + offset,
                        length_4k=pages,
                    )
                results = {}
                for name, router in routers.items():
                    epoch_dir = root / f"{name}-epoch-{epoch}"
                    epoch_dir.mkdir()
                    result = router.route_epoch(
                        trace_path=artifacts.trace_path, catalog=catalog,
                        state=ClusterState(devices, {}, {}), devices=devices,
                        admission_cursor=0, epoch_directory=epoch_dir,
                        start_timestamp_us=start + left, end_timestamp_us=start + right,
                        emit_events=True, burst_tracker=bursts[name],
                        temporal_load_tracker=temporal[name],
                    )
                    results[name] = result
                    self.assertEqual(len(expected), result.request_records)
                    self.assertEqual(sum(pages for _, pages in expected), result.host_write_blocks)
                    temporal[name].finish(start + right)
                self.assertEqual(
                    text_oracle.diagnostics(), bursts["text"].diagnostics()
                )
                self.assertEqual(
                    binary_oracle.diagnostics(), bursts["binary"].diagnostics()
                )
                self.assertEqual(
                    binary_oracle.snapshot(start + right).sparse_write_series(
                        "v0/seg_000"
                    ),
                    bursts["binary"].snapshot(start + right).sparse_write_series(
                        "v0/seg_000"
                    ),
                )
                self.assertEqual(
                    _read_events(results["text"].event_paths[0]),
                    _read_events(results["binary"].event_paths[0]),
                )
                binary_epoch_dir = root / f"binary-epoch-{epoch}"
                self.assertTrue((binary_epoch_dir / "native-route-burst.bin").is_file())
                cache_dir = root / f"prefix-epoch-{epoch}"
                routers["binary"].write_epoch_cache(
                    results["binary"], epoch_directory=binary_epoch_dir,
                    cache_directory=cache_dir,
                )
                restored = routers["binary"].load_epoch_cache(
                    cache_dir, catalog=catalog, burst_tracker=bursts["restored"],
                    temporal_load_tracker=temporal["restored"],
                )
                temporal["restored"].finish(start + right)
                self.assertTrue((cache_dir / "burst.bin").is_file())
                self.assertEqual(len(expected), restored.request_records)
                self.assertEqual(sum(pages for _, pages in expected), restored.host_write_blocks)
                self.assertEqual(
                    binary_oracle.diagnostics(), bursts["restored"].diagnostics()
                )
                self.assertEqual(
                    binary_oracle.snapshot(start + right).sparse_write_series("v0/seg_000"),
                    bursts["restored"].snapshot(start + right).sparse_write_series("v0/seg_000"),
                )
                self.assertEqual(windows["text"], windows["binary"])
                self.assertEqual(windows["text"], windows["restored"])
            self.assertEqual(2, bursts["binary"].diagnostics()["observed_host_requests"])
            self.assertEqual(5, bursts["binary"].diagnostics()["observed_host_write_blocks"])


if __name__ == "__main__":
    unittest.main()
