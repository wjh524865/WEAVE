from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import tempfile
import unittest
from weave.cluster.runner import OnlineClusterSimulator
from weave.cluster.model import MigrationMove, MigrationPlan
from weave.cluster.policies.migration import MigrationPolicy, MigrationContext
from baselines.no_migration import NoMigrationPolicy
from weave.cluster.policies.admission import RoundRobinAdmissionPolicy
from weave.placement.model import SSDDeviceSpec
from weave.simulator import SimulatorConfig, iter_live_page_extents
from weave.simulator.config import DEFAULT_SIMULATOR_BINARY
from weave.trace.global_trace import build_global_trace
from weave.trace.global_trace.format import parse_timestamp_us

@dataclass(frozen=True)
class _MoveOncePolicy(MigrationPolicy):
    name: str = "move_once"
    requires_profiles: bool = False
    requires_live_page_costs: bool = True

    def plan(self, context: MigrationContext) -> MigrationPlan:
        if context.live_pages_by_segment is None:
            raise AssertionError("runner omitted checkpoint live-page costs")
        segment_id = next(iter(context.state.assignments))
        source = context.state.assignments[segment_id]
        if source != 0:
            return MigrationPlan(policy=self.name)
        return MigrationPlan(
            policy=self.name,
            moves=(MigrationMove(
                segment_id,
                0,
                1,
                estimated_live_pages=context.live_pages_by_segment[segment_id],
            ),),
        )

class ClusterReplayTest(unittest.TestCase):
    def test_global_trace_admission_epoch_replay_and_physical_migration(self) -> None:
        binary = DEFAULT_SIMULATOR_BINARY
        if not binary.is_file():
            self.skipTest("SSD simulator binary has not been built")
        with tempfile.TemporaryDirectory(prefix="cluster-runtime-test-") as raw:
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
            with (trace_dir / "v0.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("timestamp", "disk", "lba", "length", "primitive"),
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "timestamp": "2025-12-31 23:59:55.000000",
                        "disk": "v0", "lba": 0, "length": 8,
                        "primitive": "1/write",
                    },
                    {
                        "timestamp": "2026-01-01 00:00:00.000000",
                        "disk": "v0", "lba": 0, "length": 16,
                        "primitive": "1/write",
                    },
                    {
                        "timestamp": "2026-01-01 00:00:02.000000",
                        "disk": "v0", "lba": 1024 ** 3 // 512,
                        "length": 8, "primitive": "1/write",
                    },
                    {
                        "timestamp": "2026-01-01 00:00:05.000000",
                        "disk": "v0", "lba": 0, "length": 8,
                        "primitive": "1/write",
                    },
                    {
                        "timestamp": "2026-01-01 00:00:15.000000",
                        "disk": "v0", "lba": 8, "length": 8,
                        "primitive": "1/write",
                    },
                ])
            global_trace = root / "all.trace"
            artifacts = build_global_trace(
                catalog_path=catalog_path,
                trace_dir=trace_dir,
                output_path=global_trace,
            )
            capacity = 1024 * 256
            devices = (
                SSDDeviceSpec(0, capacity, capacity),
                SSDDeviceSpec(1, capacity, capacity),
            )
            simulator = OnlineClusterSimulator(
                trace_path=artifacts.trace_path,
                trace_manifest_path=artifacts.manifest_path,
                devices=devices,
                segment_size_gb=1,
                start_timestamp_us=parse_timestamp_us(
                    "2026-01-01 00:00:00",
                    label="test start",
                ),
                warmup_duration_seconds=10,
                scheduling_interval_seconds=6,
                profile_horizon_seconds=10,
                admission_policy=RoundRobinAdmissionPolicy(),
                migration_policy=_MoveOncePolicy(),
                simulator_config=SimulatorConfig(
                    binary=binary,
                    segment_size_blocks=1024,
                    open_segments=1,
                ),
                state_dir=root / "state",
            )

            result = simulator.run()

            self.assertEqual(len(result.epochs), 3)
            self.assertEqual(result.host_write_blocks, 4)
            self.assertEqual(result.examined_request_records, 4)
            self.assertEqual(result.request_records, 3)
            self.assertEqual(
                result.dropped_out_of_capacity_request_records,
                1,
            )
            self.assertEqual(
                result.dropped_out_of_capacity_host_write_blocks,
                1,
            )
            self.assertEqual(result.affected_out_of_capacity_volume_count, 1)
            self.assertEqual(result.migration_write_blocks, 2)
            self.assertEqual(result.evaluation_host_write_blocks, 1)
            self.assertEqual(result.evaluation_physical_write_blocks, 3)
            final_epoch = result.epochs[-1].to_dict()
            self.assertIn("host_gc_waf", final_epoch)
            self.assertIn("net_physical_write_ratio", final_epoch)
            self.assertIn("host_write_imbalance", final_epoch)
            start_timestamp_us = parse_timestamp_us(
                "2026-01-01 00:00:00",
                label="test start",
            )
            self.assertEqual(
                [epoch.start_timestamp_us for epoch in result.epochs],
                [start_timestamp_us, start_timestamp_us + 6_000_000,
                 start_timestamp_us + 10_000_000],
            )
            self.assertEqual(
                [epoch.end_timestamp_us for epoch in result.epochs],
                [start_timestamp_us + 6_000_000,
                 start_timestamp_us + 10_000_000,
                 start_timestamp_us + 16_000_000],
            )
            self.assertEqual(
                [epoch.is_warmup for epoch in result.epochs],
                [True, True, False],
            )
            self.assertEqual(result.epochs[1].request_records, 0)
            self.assertEqual(result.epochs[1].actual_invalidated_pages, 2)
            self.assertEqual(
                result.final_state.assignments["v0/seg_000"],
                1,
            )
            # Normal epoch barriers retain only compact per-Segment counts.
            # Exact extents are exported lazily from the checkpoint only when
            # a physical migration actually needs its source SSD.
            simulator.ssd_pool.live_extents((0, 1))
            self.assertEqual(
                tuple(iter_live_page_extents(
                    root / "state" / "ssd-0000.live-pages.bin"
                )),
                (),
            )
            target_live = tuple(iter_live_page_extents(
                root / "state" / "ssd-0001.live-pages.bin"
            ))
            self.assertEqual(sum(item.length_4k for item in target_live), 2)

            bounded = OnlineClusterSimulator(
                trace_path=artifacts.trace_path,
                trace_manifest_path=artifacts.manifest_path,
                devices=devices,
                segment_size_gb=1,
                start_timestamp_us=start_timestamp_us,
                end_timestamp_us=start_timestamp_us + 15_000_000,
                warmup_duration_seconds=10,
                scheduling_interval_seconds=6,
                profile_horizon_seconds=10,
                admission_policy=RoundRobinAdmissionPolicy(),
                migration_policy=NoMigrationPolicy(),
                simulator_config=SimulatorConfig(
                    binary=binary,
                    segment_size_blocks=1024,
                    open_segments=1,
                ),
                state_dir=root / "bounded-state",
            ).run()
            self.assertEqual(
                [epoch.end_timestamp_us for epoch in bounded.epochs],
                [
                    start_timestamp_us + 6_000_000,
                    start_timestamp_us + 10_000_000,
                    start_timestamp_us + 15_000_000,
                ],
            )
            self.assertEqual(bounded.examined_request_records, 3)
            self.assertEqual(bounded.request_records, 2)
            self.assertEqual(bounded.host_write_blocks, 3)
            self.assertEqual(bounded.profile_source, "disabled")
            self.assertEqual(
                bounded.profile_source_diagnostics["reason"],
                "migration_policy_does_not_require_profiles",
            )
            native_router_binary = Path(
                "src/cluster_simulator/cpp/build/global_trace_router"
            )
            if native_router_binary.is_file():
                native = OnlineClusterSimulator(
                    trace_path=artifacts.trace_path,
                    trace_manifest_path=artifacts.manifest_path,
                    devices=devices,
                    segment_size_gb=1,
                    start_timestamp_us=start_timestamp_us,
                    end_timestamp_us=start_timestamp_us + 15_000_000,
                    warmup_duration_seconds=10,
                    scheduling_interval_seconds=6,
                    profile_horizon_seconds=10,
                    admission_policy=RoundRobinAdmissionPolicy(),
                    migration_policy=NoMigrationPolicy(),
                    simulator_config=SimulatorConfig(
                        binary=binary,
                        segment_size_blocks=1024,
                        open_segments=1,
                    ),
                    state_dir=root / "native-state",
                    native_router=NativeGlobalTraceRouter(
                        binary=native_router_binary,
                        progress_every_records=0,
                    ),
                ).run()
                self.assertEqual(
                    native.final_state.assignments,
                    bounded.final_state.assignments,
                )
                self.assertEqual(
                    native.temporal_load_diagnostics,
                    bounded.temporal_load_diagnostics,
                )
                self.assertEqual(len(native.epochs), len(bounded.epochs))
                for expected, actual in zip(bounded.epochs, native.epochs):
                    self.assertEqual(
                        actual.examined_request_records,
                        expected.examined_request_records,
                    )
                    self.assertEqual(actual.request_records, expected.request_records)
                    self.assertEqual(actual.host_write_blocks, expected.host_write_blocks)
                    self.assertEqual(
                        actual.dropped_out_of_capacity_request_records,
                        expected.dropped_out_of_capacity_request_records,
                    )
                    self.assertEqual(actual.host_phase_by_ssd,
                                     expected.host_phase_by_ssd)
                    self.assertEqual(actual.host_route_mode, "native_v1")
