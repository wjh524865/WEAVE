"""Native global-trace routing for bounded online cluster epochs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Mapping, Sequence

from weave.placement.model import SSDDeviceSpec
from weave.trace.global_trace.format import GLOBAL_TRACE_HEADER
from weave.cluster.binary_burst import BINARY_BURST_HEADER, BINARY_BURST_MAGIC, BINARY_BURST_RECORD, BinaryBurstReader
from weave.cluster.catalog import BLOCKS_PER_GIB, GlobalTraceCatalog
from weave.cluster.replay import global_trace_time_index_position
from weave.cluster.state import ClusterState
from weave.cluster.temporal_load import HostWriteBurstTracker, SSDHostWriteWindowTracker


NATIVE_ROUTE_SCHEMA = "wasp-cluster-native-route-v1"
ROUTING_INPUT_SCHEMA = "wasp-cluster-route-input-v1"
ADMISSIONS_SCHEMA = "wasp-cluster-route-admissions-v1"
TEMPORAL_SCHEMA = "wasp-cluster-route-temporal-v1"
BURST_SCHEMA = "wasp-cluster-route-burst-v1"
ROUTE_CACHE_SCHEMA = "wasp-cluster-route-epoch-cache-v1"
BINARY_TRACE_CACHE_SCHEMA = "wasp-global-trace-binary-cache-v1"
BINARY_TRACE_MAGIC = b"WASPGTB1"
BINARY_TRACE_HEADER = struct.Struct("<8sQQQ")
BINARY_TRACE_RECORD_BYTES = 32
DEFAULT_NATIVE_ROUTER_BINARY = (
    Path(__file__).resolve().parent / "cpp/build/global_trace_router"
)


@dataclass(frozen=True)
class NativeVolumeAdmission:
    compact_volume_id: int
    assignments: tuple[int, ...]


@dataclass(frozen=True)
class NativeRouteResult:
    event_paths: Mapping[int, Path]
    admissions: tuple[NativeVolumeAdmission, ...]
    examined_request_records: int
    request_records: int
    dropped_out_of_capacity_request_records: int
    dropped_out_of_capacity_host_write_blocks: int
    dropped_out_of_capacity_volume_ids: tuple[int, ...]
    host_write_blocks: int
    arrived_volumes: int
    admitted_segments: int
    next_admission_cursor: int
    last_replayed_timestamp_us: int | None
    next_timestamp_us: int | None
    source_records_scanned: int
    native_elapsed_seconds: float


@dataclass(frozen=True)
class NativeFrozenRouteResult:
    """Native event streams and exact aggregates for one frozen partial mapping."""

    event_paths: Mapping[int, Path]
    host_write_blocks_by_ssd: Mapping[int, int]
    host_write_blocks_by_segment: Mapping[str, int]
    host_request_records_by_segment: Mapping[str, int]
    request_records: int
    host_write_blocks: int
    source_records_scanned: int
    native_elapsed_seconds: float


@dataclass(frozen=True)
class NativeBinaryTraceCacheInfo:
    """Validated identity of the shared native trace and burst caches."""

    cache_path: Path
    manifest_path: Path
    burst_path: Path
    record_count: int
    bucket_us: int


def _strict_nonnegative_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"native route stat {key!r} is invalid")
    return value


def _optional_nonnegative_int(
    payload: Mapping[str, object],
    key: str,
) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"native route stat {key!r} is invalid")
    return value


class NativeGlobalTraceRouter:
    """Invoke the C++ router and import only bucket-level aggregates."""

    name = "native_v1"

    def __init__(
        self,
        *,
        binary: Path | str = DEFAULT_NATIVE_ROUTER_BINARY,
        progress_every_records: int = 10_000_000,
        binary_trace_cache: Path | str | None = None,
    ) -> None:
        self.binary = Path(binary).resolve()
        if not self.binary.is_file():
            raise ValueError(f"native global trace router does not exist: {self.binary}")
        if progress_every_records < 0:
            raise ValueError("native route progress interval must be non-negative")
        self.progress_every_records = progress_every_records
        self.binary_trace_cache = (
            Path(binary_trace_cache).resolve()
            if binary_trace_cache is not None
            else None
        )
        self.name = (
            "native_binary_v1"
            if self.binary_trace_cache is not None
            else "native_v1"
        )

    def _binary_cache_manifest_path(self) -> Path:
        if self.binary_trace_cache is None:
            raise RuntimeError("binary trace cache is disabled")
        return Path(f"{self.binary_trace_cache}.manifest.json")

    def _binary_burst_cache_path(self, bucket_us: int) -> Path:
        if self.binary_trace_cache is None:
            raise RuntimeError("binary trace cache is disabled")
        return Path(f"{self.binary_trace_cache}.burst-{bucket_us}")

    @staticmethod
    def _catalog_geometry(catalog: GlobalTraceCatalog) -> list[list[int]]:
        return [
            [compact_id, layout.total_blocks, layout.segment_count]
            for compact_id, layout in sorted(catalog.volumes.items())
        ]

    def _validate_binary_cache(
        self,
        trace: Path,
        *,
        catalog: GlobalTraceCatalog,
        bucket_us: int,
    ) -> bool:
        if self.binary_trace_cache is None:
            return False
        manifest_path = self._binary_cache_manifest_path()
        burst_path = self._binary_burst_cache_path(bucket_us)
        cache_exists = self.binary_trace_cache.is_file()
        burst_exists = burst_path.is_file()
        manifest_exists = manifest_path.is_file()
        if not cache_exists and not burst_exists and not manifest_exists:
            return False
        if not (cache_exists and burst_exists and manifest_exists):
            raise ValueError(
                "global binary trace cache is incomplete; remove the cache and "
                "its manifest before rebuilding"
            )
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            source_stat = trace.stat()
            with self.binary_trace_cache.open("rb") as handle:
                magic, record_bytes, record_count, reserved = (
                    BINARY_TRACE_HEADER.unpack(handle.read(BINARY_TRACE_HEADER.size))
                )
            with burst_path.open("rb") as handle:
                burst_magic, burst_record_bytes, burst_rows, burst_reserved = (
                    BINARY_BURST_HEADER.unpack(
                        handle.read(BINARY_BURST_HEADER.size)
                    )
                )
        except (OSError, json.JSONDecodeError, struct.error) as exc:
            raise ValueError("invalid global binary trace cache") from exc
        expected_bytes = BINARY_TRACE_HEADER.size + record_count * record_bytes
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != BINARY_TRACE_CACHE_SCHEMA
            or payload.get("status") != "complete"
            or payload.get("source_path") != str(trace)
            or payload.get("source_bytes") != source_stat.st_size
            or payload.get("source_mtime_ns") != source_stat.st_mtime_ns
            or payload.get("record_count") != record_count
            or payload.get("bucket_us") != bucket_us
            or payload.get("catalog_geometry") != self._catalog_geometry(catalog)
            or payload.get("binary_bytes") != self.binary_trace_cache.stat().st_size
            or payload.get("burst_rows") != burst_rows
            or payload.get("burst_bytes") != burst_path.stat().st_size
            or magic != BINARY_TRACE_MAGIC
            or record_bytes != BINARY_TRACE_RECORD_BYTES
            or reserved != 0
            or expected_bytes != self.binary_trace_cache.stat().st_size
            or burst_magic != BINARY_BURST_MAGIC
            or burst_record_bytes != BINARY_BURST_RECORD.size
            or burst_reserved != 0
            or BINARY_BURST_HEADER.size + burst_rows * burst_record_bytes
            != burst_path.stat().st_size
        ):
            raise ValueError(
                "global binary trace cache identity does not match the source trace"
            )
        return True

    def _ensure_binary_cache(
        self,
        trace: Path,
        *,
        catalog: GlobalTraceCatalog,
        routing_input: Path,
        bucket_us: int,
    ) -> None:
        if self.binary_trace_cache is None or self._validate_binary_cache(
            trace,
            catalog=catalog,
            bucket_us=bucket_us,
        ):
            return
        self.binary_trace_cache.parent.mkdir(parents=True, exist_ok=True)
        staging = self.binary_trace_cache.with_name(
            self.binary_trace_cache.name + ".writing"
        )
        burst_path = self._binary_burst_cache_path(bucket_us)
        burst_staging = burst_path.with_name(burst_path.name + ".writing")
        manifest_path = self._binary_cache_manifest_path()
        manifest_staging = manifest_path.with_name(manifest_path.name + ".writing")
        if staging.exists() or burst_staging.exists() or manifest_staging.exists():
            raise ValueError(
                "incomplete global binary trace cache staging file exists"
            )
        try:
            subprocess.run(
                [
                    str(self.binary),
                    "--prepare-binary-cache",
                    "--trace", str(trace),
                    "--binary-trace", str(staging),
                    "--binary-burst", str(burst_staging),
                    "--routing-input", str(routing_input),
                    "--bucket-us", str(bucket_us),
                    "--progress-every-records", str(self.progress_every_records),
                ],
                check=True,
            )
            with staging.open("rb") as handle:
                magic, record_bytes, record_count, reserved = (
                    BINARY_TRACE_HEADER.unpack(handle.read(BINARY_TRACE_HEADER.size))
                )
            with burst_staging.open("rb") as handle:
                burst_magic, burst_record_bytes, burst_rows, burst_reserved = (
                    BINARY_BURST_HEADER.unpack(
                        handle.read(BINARY_BURST_HEADER.size)
                    )
                )
            if (
                magic != BINARY_TRACE_MAGIC
                or record_bytes != BINARY_TRACE_RECORD_BYTES
                or reserved != 0
                or staging.stat().st_size
                != BINARY_TRACE_HEADER.size + record_count * record_bytes
                or burst_magic != BINARY_BURST_MAGIC
                or burst_record_bytes != BINARY_BURST_RECORD.size
                or burst_reserved != 0
                or burst_staging.stat().st_size
                != BINARY_BURST_HEADER.size + burst_rows * burst_record_bytes
            ):
                raise ValueError("new global binary trace cache failed validation")
            source_stat = trace.stat()
            manifest_staging.write_text(
                json.dumps({
                    "schema": BINARY_TRACE_CACHE_SCHEMA,
                    "status": "complete",
                    "source_path": str(trace),
                    "source_bytes": source_stat.st_size,
                    "source_mtime_ns": source_stat.st_mtime_ns,
                    "record_count": record_count,
                    "binary_bytes": staging.stat().st_size,
                    "bucket_us": bucket_us,
                    "catalog_geometry": self._catalog_geometry(catalog),
                    "burst_rows": burst_rows,
                    "burst_bytes": burst_staging.stat().st_size,
                }, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            staging.replace(self.binary_trace_cache)
            burst_staging.replace(burst_path)
            manifest_staging.replace(manifest_path)
        except BaseException:
            staging.unlink(missing_ok=True)
            burst_staging.unlink(missing_ok=True)
            manifest_staging.unlink(missing_ok=True)
            raise

    def validate_binary_cache(
        self,
        trace_path: Path | str,
        *,
        catalog: GlobalTraceCatalog,
    ) -> NativeBinaryTraceCacheInfo:
        """Validate the existing shared cache without scanning trace records."""

        if self.binary_trace_cache is None:
            raise ValueError("native binary trace cache is not configured")
        trace = Path(trace_path).resolve()
        manifest_path = self._binary_cache_manifest_path()
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            bucket_us = int(payload["bucket_us"])
            record_count = int(payload["record_count"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("invalid global binary trace cache manifest") from exc
        if bucket_us <= 0 or record_count < 0 or not self._validate_binary_cache(
            trace,
            catalog=catalog,
            bucket_us=bucket_us,
        ):
            raise ValueError("global binary trace cache is absent or invalid")
        return NativeBinaryTraceCacheInfo(
            cache_path=self.binary_trace_cache,
            manifest_path=manifest_path,
            burst_path=self._binary_burst_cache_path(bucket_us),
            record_count=record_count,
            bucket_us=bucket_us,
        )

    @staticmethod
    def _write_routing_input(
        path: Path,
        *,
        catalog: GlobalTraceCatalog,
        state: ClusterState,
        devices: Sequence[SSDDeviceSpec],
        admission_cursor: int,
    ) -> None:
        segment_capacity = catalog.segment_size_gb * BLOCKS_PER_GIB
        allocated = {device.ssd_id: 0 for device in devices}
        for segment_id, ssd_id in state.assignments.items():
            segment = state.segments[segment_id]
            if segment.allocated_capacity_blocks != segment_capacity:
                raise ValueError(
                    "native route requires the canonical nominal Segment capacity"
                )
            allocated[ssd_id] += segment.allocated_capacity_blocks
        with path.open("w", encoding="ascii", newline="") as handle:
            handle.write(f"# {ROUTING_INPUT_SCHEMA}\n")
            handle.write(f"P\t{segment_capacity}\t{admission_cursor}\n")
            for device in devices:
                # D1's nominal quota governs only *new* admission.  D2 may
                # deliberately migrate existing Segments onto a device whose
                # nominal allocation is already above that quota while its
                # exact live data remains safe.  The native router requires
                # current allocation <= serialized capacity, so represent
                # such a device as exactly full.  It cannot admit another
                # Segment until later migrations bring the nominal allocation
                # back below the configured D1 quota.  This matches the Python
                # RoundRobinAdmissionPolicy without reintroducing a D2 gate.
                admission_ceiling = max(
                    device.user_capacity_blocks,
                    allocated[device.ssd_id],
                )
                handle.write(
                    f"D\t{device.ssd_id}\t{admission_ceiling}\t"
                    f"{allocated[device.ssd_id]}\n"
                )
            for compact_id, volume in sorted(catalog.volumes.items()):
                handle.write(
                    f"V\t{compact_id}\t{volume.total_blocks}\t"
                    f"{volume.segment_count}\n"
                )
            for compact_id, volume in sorted(catalog.volumes.items()):
                for segment_index in range(volume.segment_count):
                    segment_id = volume.segment_id(segment_index)
                    ssd_id = state.assignments.get(segment_id)
                    if ssd_id is not None:
                        handle.write(
                            f"S\t{compact_id}\t{segment_index}\t{ssd_id}\n"
                        )

    @staticmethod
    def _frozen_owners(
        mapping: Mapping[str, int | Sequence[int]],
    ) -> dict[str, tuple[int, ...]]:
        owners: dict[str, tuple[int, ...]] = {}
        for segment_id, raw in mapping.items():
            values = (int(raw),) if isinstance(raw, int) else tuple(int(value) for value in raw)
            if not values or len(set(values)) != len(values):
                raise ValueError(
                    "frozen native route owners must be non-empty and distinct"
                )
            owners[segment_id] = values
        return owners

    @staticmethod
    def _write_frozen_routing_input(
        path: Path,
        *,
        catalog: GlobalTraceCatalog,
        owners: Mapping[str, Sequence[int]],
        ssd_ids: Sequence[int],
    ) -> None:
        devices = tuple(int(value) for value in ssd_ids)
        if not devices or len(set(devices)) != len(devices):
            raise ValueError("frozen native route requires distinct SSD ids")
        if {ssd for values in owners.values() for ssd in values} - set(devices):
            raise ValueError("frozen native route mapping references an unknown SSD")
        segment_capacity = catalog.segment_size_gb * BLOCKS_PER_GIB
        allocated = {ssd: 0 for ssd in devices}
        volumes_by_id = {
            volume.volume_id: (compact_id, volume)
            for compact_id, volume in catalog.volumes.items()
        }
        assignment_rows: list[tuple[int, int, int]] = []
        for segment_id, segment_owners in owners.items():
            try:
                volume_id, raw_index = segment_id.rsplit("/seg_", 1)
                compact_id, volume = volumes_by_id[volume_id]
                segment_index = int(raw_index)
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    "frozen native route mapping contains an unknown Segment"
                ) from exc
            if volume.segment_id(segment_index) != segment_id:
                raise ValueError(
                    "frozen native route mapping contains a non-canonical Segment"
                )
            for ssd in segment_owners:
                assignment_rows.append((compact_id, segment_index, int(ssd)))
                allocated[int(ssd)] += segment_capacity
        assignment_rows.sort()
        with path.open("w", encoding="ascii", newline="") as handle:
            handle.write(f"# {ROUTING_INPUT_SCHEMA}\n")
            handle.write(f"P\t{segment_capacity}\t0\n")
            for ssd in devices:
                capacity = max(segment_capacity, allocated[ssd])
                handle.write(f"D\t{ssd}\t{capacity}\t{allocated[ssd]}\n")
            for compact_id, volume in sorted(catalog.volumes.items()):
                handle.write(
                    f"V\t{compact_id}\t{volume.total_blocks}\t"
                    f"{volume.segment_count}\n"
                )
            for compact_id, segment_index, ssd in assignment_rows:
                handle.write(f"S\t{compact_id}\t{segment_index}\t{ssd}\n")

    def route_frozen_mapping(
        self,
        *,
        trace_path: Path | str,
        catalog: GlobalTraceCatalog,
        mapping: Mapping[str, int | Sequence[int]],
        ssd_ids: Sequence[int],
        stage_directory: Path,
        start_timestamp_us: int,
        end_timestamp_us: int,
        emit_events: bool = True,
        emit_timestamps: bool = False,
    ) -> NativeFrozenRouteResult:
        """Route an immutable Segment subset, optionally collecting only totals.

        A mapping value may list several SSDs. Each listed SSD then receives an
        identical copy of the Segment's requests, which controlled single-SSD
        experiments use to share one trace scan across independent devices.
        Without a binary cache, seek the canonical text trace through its time
        index; both paths use the same native routing and conservation checks.
        """
        if end_timestamp_us <= start_timestamp_us:
            raise ValueError("frozen native route window must be non-empty")
        owners = self._frozen_owners(mapping)
        replicated = any(len(values) > 1 for values in owners.values())
        trace = Path(trace_path).resolve()
        if self.binary_trace_cache is not None:
            self.validate_binary_cache(trace, catalog=catalog)
        position = global_trace_time_index_position(
            catalog.time_index_path,
            start_timestamp_us,
        )
        record_index = 0 if position is None else int(position[0])
        stage_directory.mkdir(parents=True, exist_ok=False)
        route_input = stage_directory / "native-route-input.tsv"
        stats_path = stage_directory / "native-route-stats.json"
        admissions_path = stage_directory / "native-route-admissions.tsv"
        temporal_path = stage_directory / "native-route-temporal.tsv"
        burst_path = stage_directory / "native-route-segment-totals.tsv"
        self._write_frozen_routing_input(
            route_input,
            catalog=catalog,
            owners=owners,
            ssd_ids=ssd_ids,
        )
        command = [
            str(self.binary),
            "--start-us", str(start_timestamp_us),
            "--end-us", str(end_timestamp_us),
            "--routing-input", str(route_input),
            "--output-dir", str(stage_directory),
            "--stats-output", str(stats_path),
            "--admissions-output", str(admissions_path),
            "--temporal-output", str(temporal_path),
            "--burst-output", str(burst_path),
            "--bucket-us", str(end_timestamp_us),
            "--emit-events", "1" if emit_events else "0",
            "--emit-burst", "1",
            "--drop-unassigned", "1",
            "--allow-replicated-owners", "1" if replicated else "0",
            "--progress-every-records", str(self.progress_every_records),
        ]
        if self.binary_trace_cache is not None:
            command.extend(["--binary-trace", str(self.binary_trace_cache), "--record-index", str(record_index)])
        else:
            command.extend(["--trace", str(trace), "--byte-offset", str(0 if position is None else position[1])])
        if emit_timestamps:
            command.extend(["--emit-timestamps", "1"])
        subprocess.run(command, check=True)
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("cannot read frozen native route stats") from exc
        if (
            not isinstance(stats, dict)
            or stats.get("schema") != NATIVE_ROUTE_SCHEMA
            or _strict_nonnegative_int(stats, "start_timestamp_us") != start_timestamp_us
            or _strict_nonnegative_int(stats, "end_timestamp_us") != end_timestamp_us
            or _strict_nonnegative_int(stats, "arrived_volumes") != 0
            or _strict_nonnegative_int(stats, "admitted_segments") != 0
            or self._read_admissions(admissions_path)
        ):
            raise ValueError("frozen native route identity or admission semantics differ")
        host_by_ssd = {int(ssd): 0 for ssd in ssd_ids}
        with temporal_path.open("r", encoding="ascii", newline="") as handle:
            if handle.readline() != f"# {TEMPORAL_SCHEMA}\n" or handle.readline().rstrip("\n") != (
                "bucket_start_us\tssd_id\thost_write_blocks"
            ):
                raise ValueError("invalid frozen native temporal output")
            for line in handle:
                _bucket, raw_ssd, raw_blocks = map(int, line.rstrip("\n").split("\t"))
                if raw_ssd not in host_by_ssd:
                    raise ValueError("frozen native temporal output contains an unknown SSD")
                host_by_ssd[raw_ssd] += raw_blocks
        blocks_by_segment = {segment_id: 0 for segment_id in mapping}
        requests_by_segment = {segment_id: 0 for segment_id in mapping}
        with burst_path.open("r", encoding="ascii", newline="") as handle:
            if handle.readline() != f"# {BURST_SCHEMA}\n" or handle.readline().rstrip("\n") != (
                "bucket_start_us\tcompact_volume_id\tsegment_index\t"
                "host_requests\thost_write_blocks"
            ):
                raise ValueError("invalid frozen native Segment totals output")
            for line in handle:
                _bucket, compact_id, segment_index, requests, blocks = map(
                    int, line.rstrip("\n").split("\t")
                )
                segment_id = catalog.volume(compact_id).segment_id(segment_index)
                if segment_id not in mapping:
                    raise ValueError("frozen native route emitted an unselected Segment")
                requests_by_segment[segment_id] += requests
                blocks_by_segment[segment_id] += blocks
        host_blocks = _strict_nonnegative_int(stats, "host_write_blocks")
        request_records = _strict_nonnegative_int(stats, "request_records")
        routed_blocks = _strict_nonnegative_int(stats, "routed_host_write_blocks")
        routed_records = _strict_nonnegative_int(stats, "routed_event_records")
        if (
            sum(host_by_ssd.values()) != routed_blocks
            or sum(blocks_by_segment.values()) != host_blocks
            or sum(requests_by_segment.values()) != request_records
            or routed_blocks != sum(
                blocks * len(owners[segment_id])
                for segment_id, blocks in blocks_by_segment.items()
            )
            or routed_records != sum(
                requests * len(owners[segment_id])
                for segment_id, requests in requests_by_segment.items()
            )
        ):
            raise ValueError("frozen native route aggregates do not conserve host requests")
        raw_event_ssds = stats.get("event_ssd_ids")
        if (
            not isinstance(raw_event_ssds, list)
            or any(type(value) is not int or value not in set(ssd_ids) for value in raw_event_ssds)
            or len(set(raw_event_ssds)) != len(raw_event_ssds)
        ):
            raise ValueError("frozen native route event SSD ids are invalid")
        event_paths = {
            int(ssd): stage_directory / f"ssd-{int(ssd):04d}.host.events"
            for ssd in raw_event_ssds
        }
        if any(not path.is_file() for path in event_paths.values()):
            raise ValueError("frozen native route omitted an event file")
        elapsed = stats.get("elapsed_seconds")
        if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
            raise ValueError("frozen native route elapsed time is invalid")
        return NativeFrozenRouteResult(
            event_paths=event_paths,
            host_write_blocks_by_ssd=host_by_ssd,
            host_write_blocks_by_segment=blocks_by_segment,
            host_request_records_by_segment=requests_by_segment,
            request_records=request_records,
            host_write_blocks=host_blocks,
            source_records_scanned=_strict_nonnegative_int(stats, "source_records_scanned"),
            native_elapsed_seconds=float(elapsed),
        )

    @staticmethod
    def _read_admissions(path: Path) -> tuple[NativeVolumeAdmission, ...]:
        admissions: list[NativeVolumeAdmission] = []
        current_volume: int | None = None
        current_assignments: list[int] = []
        with path.open("r", encoding="ascii", newline="") as handle:
            if handle.readline() != f"# {ADMISSIONS_SCHEMA}\n":
                raise ValueError("invalid native admissions header")
            if handle.readline().rstrip("\n") != (
                "compact_volume_id\tsegment_index\tssd_id"
            ):
                raise ValueError("invalid native admissions columns")
            for line_number, line in enumerate(handle, start=3):
                try:
                    compact_id, segment_index, ssd_id = map(
                        int, line.rstrip("\n").split("\t")
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"invalid native admission at {path}:{line_number}"
                    ) from exc
                if compact_id < 0 or segment_index < 0 or ssd_id < 0:
                    raise ValueError("native admission contains a negative value")
                if current_volume != compact_id:
                    if current_volume is not None:
                        admissions.append(NativeVolumeAdmission(
                            current_volume,
                            tuple(current_assignments),
                        ))
                    current_volume = compact_id
                    current_assignments = []
                if segment_index != len(current_assignments):
                    raise ValueError("native admission Segment order is invalid")
                current_assignments.append(ssd_id)
        if current_volume is not None:
            admissions.append(NativeVolumeAdmission(
                current_volume,
                tuple(current_assignments),
            ))
        if len({item.compact_volume_id for item in admissions}) != len(admissions):
            raise ValueError("native admissions repeat a Volume")
        return tuple(admissions)

    @staticmethod
    def _ingest_temporal(
        path: Path,
        tracker: SSDHostWriteWindowTracker,
    ) -> tuple[int, int]:
        rows = 0
        blocks = 0
        with path.open("r", encoding="ascii", newline="") as handle:
            if handle.readline() != f"# {TEMPORAL_SCHEMA}\n":
                raise ValueError("invalid native temporal header")
            if handle.readline().rstrip("\n") != (
                "bucket_start_us\tssd_id\thost_write_blocks"
            ):
                raise ValueError("invalid native temporal columns")
            previous_bucket: int | None = None
            seen_ssds: set[int] = set()
            for line_number, line in enumerate(handle, start=3):
                try:
                    bucket_start, ssd_id, write_blocks = map(
                        int, line.rstrip("\n").split("\t")
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"invalid native temporal row at {path}:{line_number}"
                    ) from exc
                if previous_bucket is not None and bucket_start < previous_bucket:
                    raise ValueError("native temporal buckets are not sorted")
                if bucket_start != previous_bucket:
                    previous_bucket = bucket_start
                    seen_ssds.clear()
                if ssd_id in seen_ssds:
                    raise ValueError(
                        "native temporal output repeats an SSD within a bucket"
                    )
                seen_ssds.add(ssd_id)
                tracker.observe_bucket(
                    ssd_id=ssd_id,
                    bucket_start_timestamp_us=bucket_start,
                    write_blocks=write_blocks,
                )
                rows += 1
                blocks += write_blocks
        return rows, blocks

    @staticmethod
    def _ingest_burst(
        path: Path,
        *,
        catalog: GlobalTraceCatalog,
        tracker: HostWriteBurstTracker,
    ) -> tuple[int, int, int]:
        with path.open("rb") as probe:
            if probe.read(8) == BINARY_BURST_MAGIC:
                return NativeGlobalTraceRouter._ingest_binary_burst(
                    path,
                    catalog=catalog,
                    tracker=tracker,
                )
        rows = 0
        requests = 0
        blocks = 0
        with path.open("r", encoding="ascii", newline="") as handle:
            if handle.readline() != f"# {BURST_SCHEMA}\n":
                raise ValueError("invalid native burst header")
            if handle.readline().rstrip("\n") != (
                "bucket_start_us\tcompact_volume_id\tsegment_index\t"
                "host_requests\thost_write_blocks"
            ):
                raise ValueError("invalid native burst columns")
            previous: tuple[int, int, int] | None = None
            for line_number, line in enumerate(handle, start=3):
                try:
                    (
                        bucket_start,
                        compact_id,
                        segment_index,
                        host_requests,
                        write_blocks,
                    ) = map(int, line.rstrip("\n").split("\t"))
                except ValueError as exc:
                    raise ValueError(
                        f"invalid native burst row at {path}:{line_number}"
                    ) from exc
                key = (bucket_start, compact_id, segment_index)
                if previous is not None and key <= previous:
                    raise ValueError("native burst rows are not strictly sorted")
                previous = key
                segment_id = catalog.volume(compact_id).segment_id(segment_index)
                tracker.observe_bucket(
                    segment_id=segment_id,
                    bucket_start_timestamp_us=bucket_start,
                    request_count=host_requests,
                    write_blocks=write_blocks,
                )
                rows += 1
                requests += host_requests
                blocks += write_blocks
        return rows, requests, blocks

    @staticmethod
    def _ingest_binary_burst(
        path: Path,
        *,
        catalog: GlobalTraceCatalog,
        tracker: HostWriteBurstTracker,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        slice_output: Path | None = None,
    ) -> tuple[int, int, int]:
        """Binary-search and ingest a fixed-width global or epoch burst cache."""
        reader = BinaryBurstReader(path)
        if (
            start_timestamp_us is not None
            and end_timestamp_us is not None
            and end_timestamp_us <= start_timestamp_us
        ):
            if slice_output is not None:
                slice_output.parent.mkdir(parents=True, exist_ok=True)
                slice_output.write_bytes(BINARY_BURST_HEADER.pack(
                    BINARY_BURST_MAGIC,
                    BINARY_BURST_RECORD.size,
                    0,
                    0,
                ))
            return 0, 0, 0

        def observe(
            bucket_start: int,
            compact_id: int,
            segment_index: int,
            host_requests: int,
            write_blocks: int,
        ) -> None:
            tracker.observe_bucket(
                segment_id=catalog.volume(compact_id).segment_id(
                    segment_index
                ),
                bucket_start_timestamp_us=bucket_start,
                request_count=host_requests,
                write_blocks=write_blocks,
            )

        result = reader.scan(
            observe,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            slice_output=slice_output,
        )
        return (
            result.rows_scanned,
            result.host_requests,
            result.write_blocks,
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def write_epoch_cache(
        self,
        result: NativeRouteResult,
        *,
        epoch_directory: Path,
        cache_directory: Path,
    ) -> None:
        """Publish validated route control outputs without SSD event streams."""

        if cache_directory.exists():
            raise ValueError(f"native route cache already exists: {cache_directory}")
        staging = cache_directory.with_name(cache_directory.name + ".writing")
        if staging.exists():
            raise ValueError(f"incomplete native route cache exists: {staging}")
        staging.mkdir(parents=True)
        try:
            artifacts = {}
            artifact_names = [
                ("native-route-admissions.tsv", "admissions.tsv"),
                ("native-route-temporal.tsv", "temporal.tsv"),
            ]
            if (epoch_directory / "native-route-burst.bin").is_file():
                artifact_names.append(("native-route-burst.bin", "burst.bin"))
            elif (epoch_directory / "native-route-burst.tsv").is_file():
                artifact_names.append(("native-route-burst.tsv", "burst.tsv"))
            for source_name, target_name in artifact_names:
                source = epoch_directory / source_name
                target = staging / target_name
                shutil.copyfile(source, target)
                artifacts[target_name] = {
                    "bytes": target.stat().st_size,
                    "sha256": self._sha256(target),
                }
            payload = {
                "schema": ROUTE_CACHE_SCHEMA,
                "status": "complete",
                "examined_request_records": result.examined_request_records,
                "request_records": result.request_records,
                "dropped_out_of_capacity_request_records": (
                    result.dropped_out_of_capacity_request_records
                ),
                "dropped_out_of_capacity_host_write_blocks": (
                    result.dropped_out_of_capacity_host_write_blocks
                ),
                "dropped_out_of_capacity_volume_ids": list(
                    result.dropped_out_of_capacity_volume_ids
                ),
                "host_write_blocks": result.host_write_blocks,
                "arrived_volumes": result.arrived_volumes,
                "admitted_segments": result.admitted_segments,
                "next_admission_cursor": result.next_admission_cursor,
                "last_replayed_timestamp_us": result.last_replayed_timestamp_us,
                "next_timestamp_us": result.next_timestamp_us,
                "source_records_scanned": result.source_records_scanned,
                "native_elapsed_seconds": result.native_elapsed_seconds,
                "artifacts": artifacts,
            }
            (staging / "manifest.json").write_text(
                json.dumps(payload, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            staging.replace(cache_directory)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def load_epoch_cache(
        self,
        cache_directory: Path,
        *,
        catalog: GlobalTraceCatalog,
        burst_tracker: HostWriteBurstTracker | None,
        temporal_load_tracker: SSDHostWriteWindowTracker,
    ) -> NativeRouteResult:
        """Replay compact control-plane aggregates without reading raw trace."""

        try:
            payload = json.loads(
                (cache_directory / "manifest.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid native route cache: {cache_directory}") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != ROUTE_CACHE_SCHEMA
            or payload.get("status") != "complete"
        ):
            raise ValueError(f"invalid native route cache: {cache_directory}")
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, dict):
            raise ValueError("native route cache lacks artifact identities")
        paths = {}
        burst_names = tuple(
            name for name in ("burst.bin", "burst.tsv") if name in artifacts
        )
        if len(burst_names) > 1:
            raise ValueError("native route cache has duplicate burst artifacts")
        burst_name = burst_names[0] if burst_names else None
        for name in ("admissions.tsv", "temporal.tsv", *burst_names):
            identity = artifacts.get(name)
            path = cache_directory / name
            if (
                not isinstance(identity, dict)
                or type(identity.get("bytes")) is not int
                or not isinstance(identity.get("sha256"), str)
                or not path.is_file()
                or path.stat().st_size != identity["bytes"]
                or self._sha256(path) != identity["sha256"]
            ):
                raise ValueError(f"native route cache artifact is invalid: {name}")
            paths[name] = path
        admissions = self._read_admissions(paths["admissions.tsv"])
        temporal_rows, temporal_blocks = self._ingest_temporal(
            paths["temporal.tsv"],
            temporal_load_tracker,
        )
        host_write_blocks = _strict_nonnegative_int(payload, "host_write_blocks")
        if temporal_blocks != host_write_blocks:
            raise ValueError("cached temporal aggregates do not conserve host writes")
        request_records = _strict_nonnegative_int(payload, "request_records")
        if burst_tracker is not None:
            if burst_name is None:
                raise ValueError(
                    "native route cache lacks burst history required by policy"
                )
            _rows, burst_requests, burst_blocks = self._ingest_burst(
                paths[burst_name],
                catalog=catalog,
                tracker=burst_tracker,
            )
            if burst_requests > request_records or burst_blocks > host_write_blocks:
                raise ValueError("cached burst aggregates exceed routed host writes")
        raw_dropped_ids = payload.get("dropped_out_of_capacity_volume_ids")
        if (
            not isinstance(raw_dropped_ids, list)
            or any(type(item) is not int or item < 0 for item in raw_dropped_ids)
            or raw_dropped_ids != sorted(set(raw_dropped_ids))
        ):
            raise ValueError("cached dropped Volume ids are invalid")
        elapsed = payload.get("native_elapsed_seconds")
        if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool):
            raise ValueError("cached native elapsed time is invalid")
        if _strict_nonnegative_int(payload, "arrived_volumes") != len(admissions):
            raise ValueError("cached admission Volume count does not match rows")
        if _strict_nonnegative_int(payload, "admitted_segments") != sum(
            len(item.assignments) for item in admissions
        ):
            raise ValueError("cached admission Segment count does not match rows")
        del temporal_rows
        return NativeRouteResult(
            event_paths={},
            admissions=admissions,
            examined_request_records=_strict_nonnegative_int(
                payload, "examined_request_records"
            ),
            request_records=request_records,
            dropped_out_of_capacity_request_records=_strict_nonnegative_int(
                payload, "dropped_out_of_capacity_request_records"
            ),
            dropped_out_of_capacity_host_write_blocks=_strict_nonnegative_int(
                payload, "dropped_out_of_capacity_host_write_blocks"
            ),
            dropped_out_of_capacity_volume_ids=tuple(raw_dropped_ids),
            host_write_blocks=host_write_blocks,
            arrived_volumes=_strict_nonnegative_int(payload, "arrived_volumes"),
            admitted_segments=_strict_nonnegative_int(payload, "admitted_segments"),
            next_admission_cursor=_strict_nonnegative_int(
                payload, "next_admission_cursor"
            ),
            last_replayed_timestamp_us=_optional_nonnegative_int(
                payload, "last_replayed_timestamp_us"
            ),
            next_timestamp_us=_optional_nonnegative_int(payload, "next_timestamp_us"),
            source_records_scanned=0,
            native_elapsed_seconds=0.0,
        )

    def route_epoch(
        self,
        *,
        trace_path: Path | str,
        catalog: GlobalTraceCatalog,
        state: ClusterState,
        devices: Sequence[SSDDeviceSpec],
        admission_cursor: int,
        epoch_directory: Path,
        start_timestamp_us: int,
        end_timestamp_us: int,
        emit_events: bool,
        burst_tracker: HostWriteBurstTracker | None,
        temporal_load_tracker: SSDHostWriteWindowTracker,
    ) -> NativeRouteResult:
        if end_timestamp_us <= start_timestamp_us:
            raise ValueError("native route epoch must be non-empty")
        trace = Path(trace_path).resolve()
        position = global_trace_time_index_position(
            catalog.time_index_path,
            start_timestamp_us,
        )
        if position is None:
            with trace.open("rb") as handle:
                if handle.readline() != GLOBAL_TRACE_HEADER.encode("ascii"):
                    raise ValueError("invalid global trace header")
                position = (0, handle.tell())
        record_index, offset = position
        route_input = epoch_directory / "native-route-input.tsv"
        stats_path = epoch_directory / "native-route-stats.json"
        admissions_path = epoch_directory / "native-route-admissions.tsv"
        temporal_path = epoch_directory / "native-route-temporal.tsv"
        burst_path = epoch_directory / "native-route-burst.tsv"
        self._write_routing_input(
            route_input,
            catalog=catalog,
            state=state,
            devices=devices,
            admission_cursor=admission_cursor,
        )
        bucket_us = temporal_load_tracker.bucket_seconds * 1_000_000
        # Burst is an independently prepared control-plane input.  Logical-WSS
        # boundaries use only complete buckets contained in the epoch; partial
        # edge buckets are deliberately omitted rather than reading future data.
        use_binary_burst = (
            self.binary_trace_cache is not None
            and burst_tracker is not None
        )
        if self.binary_trace_cache is not None:
            self._ensure_binary_cache(
                trace,
                catalog=catalog,
                routing_input=route_input,
                bucket_us=bucket_us,
            )
        command = [
            str(self.binary),
            "--start-us", str(start_timestamp_us),
            "--end-us", str(end_timestamp_us),
            "--routing-input", str(route_input),
            "--output-dir", str(epoch_directory),
            "--stats-output", str(stats_path),
            "--admissions-output", str(admissions_path),
            "--temporal-output", str(temporal_path),
            "--burst-output", str(burst_path),
            "--bucket-us", str(bucket_us),
            "--emit-events", "1" if emit_events else "0",
            "--emit-burst", (
                "1" if burst_tracker is not None and not use_binary_burst else "0"
            ),
            "--progress-every-records", str(self.progress_every_records),
        ]
        if self.binary_trace_cache is not None:
            command.extend([
                "--binary-trace", str(self.binary_trace_cache),
                "--record-index", str(record_index),
            ])
        else:
            command.extend(["--trace", str(trace), "--byte-offset", str(offset)])
        subprocess.run(command, check=True)
        try:
            raw_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("cannot read native route stats") from exc
        if not isinstance(raw_stats, dict) or raw_stats.get("schema") != NATIVE_ROUTE_SCHEMA:
            raise ValueError("invalid native route stats schema")
        stats: Mapping[str, object] = raw_stats
        if (
            _strict_nonnegative_int(stats, "start_timestamp_us")
            != start_timestamp_us
            or _strict_nonnegative_int(stats, "end_timestamp_us")
            != end_timestamp_us
        ):
            raise ValueError("native route stats epoch identity does not match")
        elapsed = stats.get("elapsed_seconds")
        if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
            raise ValueError("native route elapsed_seconds is invalid")
        admissions = self._read_admissions(admissions_path)
        arrived_volumes = _strict_nonnegative_int(stats, "arrived_volumes")
        admitted_segments = _strict_nonnegative_int(stats, "admitted_segments")
        if arrived_volumes != len(admissions):
            raise ValueError("native admission Volume count does not match stats")
        if admitted_segments != sum(len(item.assignments) for item in admissions):
            raise ValueError("native admission Segment count does not match stats")

        temporal_rows, temporal_blocks = self._ingest_temporal(
            temporal_path,
            temporal_load_tracker,
        )
        host_write_blocks = _strict_nonnegative_int(stats, "host_write_blocks")
        if (
            temporal_rows != _strict_nonnegative_int(stats, "temporal_rows")
            or temporal_blocks != host_write_blocks
        ):
            raise ValueError("native temporal aggregates do not conserve host writes")
        request_records = _strict_nonnegative_int(stats, "request_records")
        if burst_tracker is not None:
            if use_binary_burst:
                if _strict_nonnegative_int(stats, "burst_rows") != 0:
                    raise ValueError("native route emitted duplicate burst aggregates")
                contained_start_us = (
                    (start_timestamp_us + bucket_us - 1) // bucket_us
                ) * bucket_us
                contained_end_us = (end_timestamp_us // bucket_us) * bucket_us
                _burst_rows, burst_requests, burst_blocks = (
                    self._ingest_binary_burst(
                        self._binary_burst_cache_path(bucket_us),
                        catalog=catalog,
                        tracker=burst_tracker,
                        start_timestamp_us=contained_start_us,
                        end_timestamp_us=contained_end_us,
                        slice_output=epoch_directory / "native-route-burst.bin",
                    )
                )
            else:
                burst_rows, burst_requests, burst_blocks = self._ingest_burst(
                    burst_path,
                    catalog=catalog,
                    tracker=burst_tracker,
                )
                if burst_rows != _strict_nonnegative_int(stats, "burst_rows"):
                    raise ValueError("native burst row count does not match stats")
            exact_window = (
                start_timestamp_us % bucket_us == 0
                and end_timestamp_us % bucket_us == 0
            )
            if (
                (exact_window and (
                    burst_requests != request_records
                    or burst_blocks != host_write_blocks
                ))
                or burst_requests > request_records
                or burst_blocks > host_write_blocks
            ):
                raise ValueError(
                    "native burst aggregates are inconsistent with host writes: "
                    f"epoch=[{start_timestamp_us},{end_timestamp_us}), "
                    f"global_burst_cache={use_binary_burst}, "
                    f"requests={burst_requests}/{request_records}, "
                    f"pages={burst_blocks}/{host_write_blocks} "
                    "(burst/route)"
                )
        elif _strict_nonnegative_int(stats, "burst_rows") != 0:
            raise ValueError("native route emitted unexpected burst aggregates")

        raw_event_ssds = stats.get("event_ssd_ids")
        if (
            not isinstance(raw_event_ssds, list)
            or any(type(item) is not int or item < 0 for item in raw_event_ssds)
            or len(set(raw_event_ssds)) != len(raw_event_ssds)
        ):
            raise ValueError("native route event SSD ids are invalid")
        event_paths = {
            ssd_id: epoch_directory / f"ssd-{ssd_id:04d}.host.events"
            for ssd_id in raw_event_ssds
        }
        if emit_events:
            if any(not path.is_file() for path in event_paths.values()):
                raise ValueError("native route omitted an event file")
        elif event_paths:
            raise ValueError("native route emitted events for a reused warm-up epoch")

        raw_dropped_ids = stats.get("dropped_out_of_capacity_volume_ids")
        if (
            not isinstance(raw_dropped_ids, list)
            or any(type(item) is not int or item < 0 for item in raw_dropped_ids)
            or raw_dropped_ids != sorted(set(raw_dropped_ids))
        ):
            raise ValueError("native dropped Volume ids are invalid")
        return NativeRouteResult(
            event_paths=event_paths,
            admissions=admissions,
            examined_request_records=_strict_nonnegative_int(
                stats, "examined_request_records"
            ),
            request_records=request_records,
            dropped_out_of_capacity_request_records=_strict_nonnegative_int(
                stats, "dropped_out_of_capacity_request_records"
            ),
            dropped_out_of_capacity_host_write_blocks=_strict_nonnegative_int(
                stats, "dropped_out_of_capacity_host_write_blocks"
            ),
            dropped_out_of_capacity_volume_ids=tuple(raw_dropped_ids),
            host_write_blocks=host_write_blocks,
            arrived_volumes=arrived_volumes,
            admitted_segments=admitted_segments,
            next_admission_cursor=_strict_nonnegative_int(
                stats, "next_admission_cursor"
            ),
            last_replayed_timestamp_us=_optional_nonnegative_int(
                stats, "last_replayed_timestamp_us"
            ),
            next_timestamp_us=_optional_nonnegative_int(
                stats, "next_timestamp_us"
            ),
            source_records_scanned=_strict_nonnegative_int(
                stats, "source_records_scanned"
            ),
            native_elapsed_seconds=float(elapsed),
        )


__all__ = [
    "DEFAULT_NATIVE_ROUTER_BINARY",
    "NATIVE_ROUTE_SCHEMA",
    "ROUTE_CACHE_SCHEMA",
    "BINARY_TRACE_CACHE_SCHEMA",
    "NativeBinaryTraceCacheInfo",
    "NativeFrozenRouteResult",
    "NativeGlobalTraceRouter",
    "NativeRouteResult",
    "NativeVolumeAdmission",
]
