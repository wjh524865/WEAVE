"""Epoch/run accounting and safe migration-batch metric aggregation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

from weave.cluster.model import MigrationPlan
from weave.cluster.state import ClusterState


@dataclass(frozen=True)
class ClusterEpochResult:
    epoch_index: int
    is_warmup: bool
    start_timestamp_us: int
    end_timestamp_us: int
    ssd_ids: tuple[int, ...]
    examined_request_records: int
    request_records: int
    dropped_out_of_capacity_request_records: int
    dropped_out_of_capacity_host_write_blocks: int
    dropped_out_of_capacity_volume_ids: tuple[int, ...]
    host_write_blocks: int
    arrived_volumes: int
    admitted_segments: int
    eligible_profiled_segments: int
    pending_profiled_segments: int
    profile_source: str
    profile_window_end_timestamp_us: int | None
    host_route_mode: str
    host_route_source_records_scanned: int
    native_route_wall_seconds: float
    ssd_replay_mode: str
    host_replay_wall_seconds: float
    host_ssd_wall_seconds: float
    profile_snapshot_wall_seconds: float
    live_page_count_wall_seconds: float
    migration_planner_wall_seconds: float
    migration_materialization_wall_seconds: float
    migration_plan: MigrationPlan
    actual_migration_write_blocks: int
    actual_invalidated_pages: int
    migration_ssd_wall_seconds: float
    epoch_wall_seconds: float
    host_phase_by_ssd: Mapping[int, Mapping[str, int | bool]]
    migration_phase_by_ssd: Mapping[int, Mapping[str, int | bool]]
    host_ssd_timing_by_ssd: Mapping[int, Mapping[str, int | float | str]]
    migration_ssd_timing_by_ssd: Mapping[int, Mapping[str, int | float | str]]
    host_ssd_scheduler: Mapping[str, int | float]
    migration_ssd_scheduler: Mapping[str, int | float]

    @property
    def gc_write_blocks(self) -> int:
        return sum(
            metrics.get("gc_write_blocks", 0)
            for phase in (self.host_phase_by_ssd, self.migration_phase_by_ssd)
            for metrics in phase.values()
        )

    @property
    def host_phase_gc_write_blocks(self) -> int:
        return sum(
            metrics.get("gc_write_blocks", 0)
            for metrics in self.host_phase_by_ssd.values()
        )

    @property
    def migration_phase_gc_write_blocks(self) -> int:
        return sum(
            metrics.get("gc_write_blocks", 0)
            for metrics in self.migration_phase_by_ssd.values()
        )

    @property
    def physical_write_blocks(self) -> int:
        return (
            self.host_write_blocks
            + self.actual_migration_write_blocks
            + self.gc_write_blocks
        )

    @property
    def host_gc_waf(self) -> float:
        """Per-window device WAF, excluding cluster-level migration writes."""

        if self.host_write_blocks <= 0:
            return 0.0
        return (
            self.host_write_blocks + self.gc_write_blocks
        ) / self.host_write_blocks

    @property
    def net_physical_write_ratio(self) -> float:
        """Per-window physical writes including migration, divided by host writes."""

        if self.host_write_blocks <= 0:
            return 0.0
        return self.physical_write_blocks / self.host_write_blocks

    def host_write_imbalance(self) -> dict[str, object]:
        """Return inspectable per-SSD logical-write imbalance for this window."""

        by_ssd = {
            str(ssd_id): int(
                self.host_phase_by_ssd.get(ssd_id, {}).get("host_write_blocks", 0)
            )
            for ssd_id in self.ssd_ids
        }
        values = tuple(by_ssd.values())
        mean = sum(values) / len(values) if values else 0.0
        cv = (
            math.sqrt(
                sum((value - mean) ** 2 for value in values) / len(values)
            )
            / mean
            if mean > 0.0
            else 0.0
        )
        ordered = sorted(values)

        def percentile(percent: float) -> float:
            if not ordered:
                return 0.0
            position = (len(ordered) - 1) * percent
            lower = math.floor(position)
            upper = math.ceil(position)
            if lower == upper:
                return float(ordered[lower])
            weight = position - lower
            return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

        return {
            "host_write_blocks_by_ssd": by_ssd,
            "mean_host_write_blocks": mean,
            "p95_host_write_blocks": percentile(0.95),
            "p99_host_write_blocks": percentile(0.99),
            "coefficient_of_variation": cv,
            "max_to_mean_ratio": max(values) / mean if mean > 0.0 else 0.0,
        }

    def to_dict(self) -> dict[str, object]:
        timing_io_fields = (
            "checkpoint_read_bytes",
            "event_read_bytes",
            "checkpoint_write_bytes",
            "live_page_index_write_bytes",
            "live_count_write_bytes",
        )

        def phase_io(
            timing: Mapping[int, Mapping[str, int | float | str]],
        ) -> dict[str, int]:
            return {
                field: sum(
                    int(metrics.get(field, 0))
                    for metrics in timing.values()
                )
                for field in timing_io_fields
            }

        return {
            "epoch_index": self.epoch_index,
            "is_warmup": self.is_warmup,
            "start_timestamp_us": self.start_timestamp_us,
            "end_timestamp_us": self.end_timestamp_us,
            "profile_source": self.profile_source,
            "profile_window_end_timestamp_us": (
                self.profile_window_end_timestamp_us
            ),
            "host_route_mode": self.host_route_mode,
            "host_route_source_records_scanned": (
                self.host_route_source_records_scanned
            ),
            "native_route_wall_seconds": self.native_route_wall_seconds,
            "ssd_replay_mode": self.ssd_replay_mode,
            "host_replay_wall_seconds": self.host_replay_wall_seconds,
            "host_ssd_wall_seconds": self.host_ssd_wall_seconds,
            "profile_snapshot_wall_seconds": self.profile_snapshot_wall_seconds,
            "live_page_count_wall_seconds": self.live_page_count_wall_seconds,
            "migration_planner_wall_seconds": self.migration_planner_wall_seconds,
            "migration_materialization_wall_seconds": (
                self.migration_materialization_wall_seconds
            ),
            "epoch_wall_seconds": self.epoch_wall_seconds,
            "examined_request_records": self.examined_request_records,
            "request_records": self.request_records,
            "dropped_out_of_capacity_request_records": (
                self.dropped_out_of_capacity_request_records
            ),
            "dropped_out_of_capacity_host_write_blocks": (
                self.dropped_out_of_capacity_host_write_blocks
            ),
            "affected_out_of_capacity_volume_count": len(
                self.dropped_out_of_capacity_volume_ids
            ),
            "host_write_blocks": self.host_write_blocks,
            "arrived_volumes": self.arrived_volumes,
            "admitted_segments": self.admitted_segments,
            "eligible_profiled_segments": self.eligible_profiled_segments,
            "pending_profiled_segments": self.pending_profiled_segments,
            "migration": {
                "plan": self.migration_plan.to_dict(),
                "committed_live_pages_by_reason": {
                    reason: sum(move.estimated_live_pages for move in self.migration_plan.moves if move.reason == reason)
                    for reason in sorted({move.reason for move in self.migration_plan.moves})
                },
                "committed_live_pages_in_by_ssd": {
                    str(ssd): sum(move.estimated_live_pages for move in self.migration_plan.moves if move.target_ssd_id == ssd)
                    for ssd in self.ssd_ids
                },
                "committed_live_pages_out_by_ssd": {
                    str(ssd): sum(move.estimated_live_pages for move in self.migration_plan.moves if move.source_ssd_id == ssd)
                    for ssd in self.ssd_ids
                },
                "mapping_changed": bool(self.migration_plan.moves),
                "actual_migration_segment_count": self.migration_plan.moved_segments,
                "actual_migration_write_blocks": (
                    self.actual_migration_write_blocks
                ),
                "actual_invalidated_pages": self.actual_invalidated_pages,
                "ssd_wall_seconds": self.migration_ssd_wall_seconds,
            },
            "gc_write_blocks": self.gc_write_blocks,
            "physical_write_blocks": self.physical_write_blocks,
            "runtime_seconds": {
                "host_trace_route_and_event_write": self.host_replay_wall_seconds,
                "host_ssd_advance": self.host_ssd_wall_seconds,
                "profile_snapshot": self.profile_snapshot_wall_seconds,
                "live_page_count": self.live_page_count_wall_seconds,
                "migration_planner": self.migration_planner_wall_seconds,
                "migration_materialization": (
                    self.migration_materialization_wall_seconds
                ),
                "migration_ssd_advance": self.migration_ssd_wall_seconds,
                "epoch_total": self.epoch_wall_seconds,
            },
            "runtime_io_bytes": {
                "host_route": {
                    "event_write_bytes": int(
                        self.host_ssd_scheduler.get(
                            "host_event_write_bytes", 0
                        )
                    ),
                },
                "host_ssd_advance": phase_io(self.host_ssd_timing_by_ssd),
                "migration_materialization": {
                    key: int(self.migration_ssd_scheduler.get(key, 0))
                    for key in (
                        "selected_checkpoint_scan_bytes",
                        "selection_input_write_bytes",
                        "selected_extent_write_bytes",
                        "selected_extent_read_bytes",
                        "spool_write_bytes",
                        "spool_read_bytes",
                        "migration_event_write_bytes",
                    )
                },
                "migration_ssd_advance": phase_io(
                    self.migration_ssd_timing_by_ssd
                ),
            },
            "host_gc_waf": self.host_gc_waf,
            "net_physical_write_ratio": self.net_physical_write_ratio,
            "host_write_imbalance": self.host_write_imbalance(),
            "host_phase_by_ssd": {
                str(ssd_id): dict(metrics)
                for ssd_id, metrics in self.host_phase_by_ssd.items()
            },
            "migration_phase_by_ssd": {
                str(ssd_id): dict(metrics)
                for ssd_id, metrics in self.migration_phase_by_ssd.items()
            },
            "host_ssd_timing_by_ssd": {
                str(ssd_id): dict(metrics)
                for ssd_id, metrics in self.host_ssd_timing_by_ssd.items()
            },
            "migration_ssd_timing_by_ssd": {
                str(ssd_id): dict(metrics)
                for ssd_id, metrics in self.migration_ssd_timing_by_ssd.items()
            },
            "host_ssd_scheduler": dict(self.host_ssd_scheduler),
            "migration_ssd_scheduler": dict(self.migration_ssd_scheduler),
        }


@dataclass(frozen=True)
class OnlineClusterRunResult:
    admission_policy: str
    migration_policy: str
    profile_source: str
    profile_source_diagnostics: Mapping[str, object]
    burst_diagnostics: Mapping[str, object]
    temporal_load_diagnostics: Mapping[str, object]
    epochs: tuple[ClusterEpochResult, ...]
    cold_start_assignments: Mapping[str, int]
    final_state: ClusterState

    @property
    def examined_request_records(self) -> int:
        return sum(epoch.examined_request_records for epoch in self.epochs)

    @property
    def request_records(self) -> int:
        return sum(epoch.request_records for epoch in self.epochs)

    @property
    def dropped_out_of_capacity_request_records(self) -> int:
        return sum(
            epoch.dropped_out_of_capacity_request_records
            for epoch in self.epochs
        )

    @property
    def dropped_out_of_capacity_host_write_blocks(self) -> int:
        return sum(
            epoch.dropped_out_of_capacity_host_write_blocks
            for epoch in self.epochs
        )

    @property
    def affected_out_of_capacity_volume_count(self) -> int:
        return len({
            compact_id
            for epoch in self.epochs
            for compact_id in epoch.dropped_out_of_capacity_volume_ids
        })

    @property
    def host_write_blocks(self) -> int:
        return sum(epoch.host_write_blocks for epoch in self.epochs)

    @property
    def migration_write_blocks(self) -> int:
        return sum(epoch.actual_migration_write_blocks for epoch in self.epochs)

    @property
    def gc_write_blocks(self) -> int:
        return sum(epoch.gc_write_blocks for epoch in self.epochs)

    @property
    def physical_write_blocks(self) -> int:
        return (
            self.host_write_blocks
            + self.migration_write_blocks
            + self.gc_write_blocks
        )

    @property
    def evaluation_host_write_blocks(self) -> int:
        return sum(
            epoch.host_write_blocks
            for epoch in self.epochs
            if not epoch.is_warmup
        )

    @property
    def evaluation_gc_write_blocks(self) -> int:
        return sum(
            epoch.migration_phase_gc_write_blocks
            + (0 if epoch.is_warmup else epoch.host_phase_gc_write_blocks)
            for epoch in self.epochs
        )

    @property
    def evaluation_physical_write_blocks(self) -> int:
        return (
            self.evaluation_host_write_blocks
            + self.migration_write_blocks
            + self.evaluation_gc_write_blocks
        )

    def migration_diagnostics_summary(self) -> dict[str, object]:
        """Summarize the component-role planner and committed physical moves."""
        status_counts: dict[str, int] = {}
        initialized = active = operational = 0
        planner_seconds = 0.0
        for epoch in self.epochs:
            diagnostics = epoch.migration_plan.diagnostics
            status = diagnostics.get("status")
            if not isinstance(status, str):
                skipped = diagnostics.get("skipped")
                status = f"skipped:{skipped}" if isinstance(skipped, str) else "completed"
            status_counts[status] = status_counts.get(status, 0) + 1
            if diagnostics.get("migration_algorithm") == "role_total_affinity_minimum_copy_v1":
                initialized += int(bool(diagnostics.get("role_backend_initialized")))
                active += int(bool(diagnostics.get("before", {}).get("roles")))
                operational += int(status in {
                    "planned_total_affinity_migrations", "verified_resident_layout",
                    "decision_already_committed",
                })
            timing = diagnostics.get("planning_seconds", 0.0)
            if isinstance(timing, Mapping):
                timing = timing.get("total", 0.0)
            if isinstance(timing, (int, float)):
                planner_seconds += float(timing)
        if self.migration_policy != "weave":
            outcome = "not_applicable"
        elif initialized == 0:
            outcome = "not_initialized"
        elif active == 0:
            outcome = "no_active_roles"
        elif operational == 0:
            outcome = "not_operational"
        else:
            outcome = "operational"
        return {
            "outcome": outcome,
            "status_counts": dict(sorted(status_counts.items())),
            "initialized_epoch_count": initialized,
            "active_component_epoch_count": active,
            "operational_component_epoch_count": operational,
            "planned_migration_segment_count": sum(e.migration_plan.moved_segments for e in self.epochs),
            "mapping_changed_epoch_count": sum(bool(e.migration_plan.moves) for e in self.epochs),
            "actual_migration_live_pages": self.migration_write_blocks,
            "planner_runtime_seconds": planner_seconds,
        }

    def summary(self) -> dict[str, object]:
        return {
            "admission_policy": self.admission_policy,
            "migration_policy": self.migration_policy,
            "profile_source": self.profile_source,
            "profile_source_diagnostics": dict(self.profile_source_diagnostics),
            "burst": dict(self.burst_diagnostics),
            "temporal_load": dict(self.temporal_load_diagnostics),
            "migration_diagnostics": self.migration_diagnostics_summary(),
            "epochs": len(self.epochs),
            "volumes": len({
                segment.volume_id
                for segment in self.final_state.segments.values()
            }),
            "segments": len(self.final_state.segments),
            "examined_request_records": self.examined_request_records,
            "request_records": self.request_records,
            "dropped_out_of_capacity_request_records": (
                self.dropped_out_of_capacity_request_records
            ),
            "dropped_out_of_capacity_host_write_blocks": (
                self.dropped_out_of_capacity_host_write_blocks
            ),
            "affected_out_of_capacity_volume_count": (
                self.affected_out_of_capacity_volume_count
            ),
            "host_write_blocks": self.host_write_blocks,
            "migration_write_blocks": self.migration_write_blocks,
            "gc_write_blocks": self.gc_write_blocks,
            "physical_write_blocks": self.physical_write_blocks,
            "runtime_seconds": {
                "host_trace_route_and_event_write": sum(
                    epoch.host_replay_wall_seconds for epoch in self.epochs
                ),
                "native_trace_route": sum(
                    epoch.native_route_wall_seconds for epoch in self.epochs
                ),
                "host_ssd_advance": sum(
                    epoch.host_ssd_wall_seconds for epoch in self.epochs
                ),
                "profile_snapshot": sum(
                    epoch.profile_snapshot_wall_seconds for epoch in self.epochs
                ),
                "live_page_count": sum(
                    epoch.live_page_count_wall_seconds for epoch in self.epochs
                ),
                "migration_planner": sum(
                    epoch.migration_planner_wall_seconds for epoch in self.epochs
                ),
                "migration_materialization": sum(
                    epoch.migration_materialization_wall_seconds
                    for epoch in self.epochs
                ),
                "migration_ssd_advance": sum(
                    epoch.migration_ssd_wall_seconds for epoch in self.epochs
                ),
                "epoch_total": sum(
                    epoch.epoch_wall_seconds for epoch in self.epochs
                ),
            },
            "evaluation_host_write_blocks": self.evaluation_host_write_blocks,
            "evaluation_migration_write_blocks": self.migration_write_blocks,
            "evaluation_gc_write_blocks": self.evaluation_gc_write_blocks,
            "evaluation_physical_write_blocks": (
                self.evaluation_physical_write_blocks
            ),
            "cluster_physical_write_ratio": (
                self.physical_write_blocks / self.host_write_blocks
                if self.host_write_blocks else 0.0
            ),
            "evaluation_cluster_physical_write_ratio": (
                self.evaluation_physical_write_blocks
                / self.evaluation_host_write_blocks
                if self.evaluation_host_write_blocks else 0.0
            ),
        }


EpochCallback = Callable[[ClusterEpochResult], None]


def merge_phase_metrics(phases: Sequence[Mapping]) -> dict:
    """Sum event-counter deltas, never cumulative checkpoint counters."""
    merged: dict = {}
    for phase in phases:
        for ssd_id, metrics in phase.items():
            target = merged.setdefault(ssd_id, {})
            for key, value in metrics.items():
                if key == "live_pages_before":
                    target.setdefault(key, value)
                elif key == "live_pages_after":
                    target[key] = value
                else:
                    target[key] = target.get(key, 0) + value
    return merged


def merge_timing_metrics(phases: Sequence[Mapping]) -> dict:
    merged: dict = {}
    for phase in phases:
        for ssd_id, metrics in phase.items():
            target = merged.setdefault(ssd_id, {})
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    target[key] = (
                        max(target.get(key, 0), value)
                        if "peak" in key or "rss" in key
                        else target.get(key, 0) + value
                    )
                else:
                    target[key] = value
    return merged
