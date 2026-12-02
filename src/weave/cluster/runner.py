"""End-to-end epoch replay over a checkpointed multi-SSD cluster."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Callable, Mapping, Sequence

import numpy as np

from weave.placement.model import SSDDeviceSpec
from weave.placement.problem import BalanceGuardrails
from weave.simulator import LivePageExtent, SSDEvent, SSDEventWriter, SimulatorConfig, write_event_file
from weave.trace import sectors_to_4k_block_range
from weave.cluster.catalog import GlobalTraceCatalog
from weave.cluster.epoch import ClusterEpochResult, OnlineClusterRunResult, EpochCallback
from weave.cluster.migration import apply_migration_plan, build_migration_batches, count_live_pages_by_segment, count_native_live_pages_by_segment, materialize_migration_event_files
from weave.cluster.model import AdmissionDecision, MigrationPlan
from weave.cluster.migration_round import merge_migration_outputs
from weave.cluster.native_route import NativeGlobalTraceRouter, NativeRouteResult
from weave.cluster.policies.admission import AdmissionContext, AdmissionPolicy, RoundRobinAdmissionPolicy
from weave.cluster.policies.migration import MigrationContext, MigrationPolicy
from weave.profiler import OnlineSegmentProfiler, ProfileSnapshot, SegmentProfileSource
from weave.roles import RoleActivationDecision, RoleActivationGate, RoleCatalog, RoleGenerator
from weave.cluster.replay import GlobalTraceCursor
from weave.cluster.ssd_pool import CheckpointedSSDPool
from weave.cluster.state import ClusterState
from weave.cluster.temporal_load import HostWriteBurstSnapshot, HostWriteBurstTracker, HostWriteWindowCallback, SSDHostWriteWindowTracker


def validate_weave_profile_window_schedule(
    *,
    migration_policy_name: str,
    profile_horizon_seconds: int,
    scheduling_interval_seconds: int,
) -> None:
    """Reject schedules that cannot expose adjacent fixed-H evidence windows."""

    if (
        migration_policy_name == "weave"
        and profile_horizon_seconds % scheduling_interval_seconds != 0
    ):
        raise ValueError(
            "Weave profile_horizon_seconds must be an integer multiple "
            "of scheduling_interval_seconds"
        )


class OnlineClusterSimulator:
    """Replay admissions, profiling, migrations, and SSD effects by epoch."""

    def __init__(
        self,
        *,
        trace_path: Path | str,
        trace_manifest_path: Path | str,
        devices: Sequence[SSDDeviceSpec],
        segment_size_gb: int,
        start_timestamp_us: int,
        end_timestamp_us: int | None = None,
        warmup_duration_seconds: int,
        warmup_end_timestamp_us: int | None = None,
        scheduling_interval_seconds: int,
        profile_horizon_seconds: int,
        admission_policy: AdmissionPolicy,
        migration_policy: MigrationPolicy,
        simulator_config: SimulatorConfig,
        state_dir: Path | str,
        guardrails: BalanceGuardrails | None = None,
        min_completed_intervals: int = 10,
        profile_source: SegmentProfileSource | None = None,
        burst_bucket_seconds: int = 10,
        burst_lookback_seconds: int | None = None,
        max_workers: int | None = None,
        min_free_bytes: int = 0,
        host_memory_reserve_bytes: int = 0,
        initial_worker_memory_bytes: int | None = None,
        replay_prefix_duration_seconds: int | None = None,
        replay_prefix_end_timestamp_us: int | None = None,
        replay_prefix_state_out: Path | str | None = None,
        replay_prefix_state_in: Path | str | None = None,
        replay_prefix_state_identity: str | None = None,
        replay_prefix_requires_burst_history: bool = False,
        consume_replay_prefix_state: bool = False,
        stop_after_migration_timestamp_us: int | None = None,
        ssd_pool: CheckpointedSSDPool | None = None,
        native_router: NativeGlobalTraceRouter | None = None,
        planned_live_data_capacity_blocks: int | None = None,
        first_migration_delay_seconds: int = 0,
        progress_callback: Callable[[Mapping[str, object]], None] | None = None,
        role_generator: RoleGenerator | None = None,
        role_activation_gate: RoleActivationGate | None = None,
    ) -> None:
        if start_timestamp_us < 0:
            raise ValueError("start_timestamp_us must be non-negative")
        if end_timestamp_us is not None and end_timestamp_us <= start_timestamp_us:
            raise ValueError("end_timestamp_us must be later than start_timestamp_us")
        if warmup_duration_seconds <= 0:
            raise ValueError("warmup_duration_seconds must be positive")
        if scheduling_interval_seconds <= 0:
            raise ValueError("scheduling_interval_seconds must be positive")
        if type(first_migration_delay_seconds) is not int or first_migration_delay_seconds < 0:
            raise ValueError("first migration delay must be non-negative integer seconds")
        if migration_policy.requires_capacity_limits and planned_live_data_capacity_blocks is None:
            raise ValueError("load-constrained migration requires an explicit planned live capacity P")
        resolved_warmup_end_timestamp_us = (
            start_timestamp_us + warmup_duration_seconds * 1_000_000
            if warmup_end_timestamp_us is None
            else warmup_end_timestamp_us
        )
        if resolved_warmup_end_timestamp_us <= start_timestamp_us:
            raise ValueError("warm-up boundary must follow start_timestamp_us")
        if (
            replay_prefix_duration_seconds is not None
            and replay_prefix_end_timestamp_us is not None
        ):
            raise ValueError(
                "replay prefix duration and exact end timestamp are mutually exclusive"
            )
        prefix_end_us = replay_prefix_end_timestamp_us
        if replay_prefix_duration_seconds is not None:
            prefix_end_us = (
                start_timestamp_us
                + replay_prefix_duration_seconds * 1_000_000
            )
        prefix_builder_ends_at_warmup = (
            replay_prefix_state_out is not None
            and prefix_end_us == resolved_warmup_end_timestamp_us
            and end_timestamp_us == resolved_warmup_end_timestamp_us
        )
        if (
            end_timestamp_us is not None
            and end_timestamp_us <= resolved_warmup_end_timestamp_us
            and not prefix_builder_ends_at_warmup
        ):
            raise ValueError("end_timestamp_us must leave workload after warm-up")
        decision_coordinate = getattr(
            profile_source, "decision_coordinate", "wall_clock"
        )
        if decision_coordinate == "wall_clock":
            validate_weave_profile_window_schedule(
                migration_policy_name=migration_policy.name,
                profile_horizon_seconds=profile_horizon_seconds,
                scheduling_interval_seconds=scheduling_interval_seconds,
            )
        elif end_timestamp_us is None:
            raise ValueError(
                "logical profile decision boundaries require end_timestamp_us"
            )
        if warmup_end_timestamp_us is not None and decision_coordinate != "wall_clock":
            if profile_source is None or (
                profile_source.next_decision_timestamp_us(
                    resolved_warmup_end_timestamp_us - 1
                )
                != resolved_warmup_end_timestamp_us
            ):
                raise ValueError(
                    "logical warm-up must coincide with a profile boundary"
                )
        if replay_prefix_state_out is not None and replay_prefix_state_in is not None:
            raise ValueError("replay-prefix SSD state input/output are mutually exclusive")
        if consume_replay_prefix_state and replay_prefix_state_in is None:
            raise ValueError("replay-prefix SSD state consumption requires an input")
        if stop_after_migration_timestamp_us is not None:
            if (
                type(stop_after_migration_timestamp_us) is not int
                or stop_after_migration_timestamp_us <= start_timestamp_us
            ):
                raise ValueError(
                    "migration-only terminal boundary must be an integer "
                    "timestamp after start"
                )
            if migration_policy.name == "no_migration":
                raise ValueError(
                    "migration-only terminal boundary requires a migration policy"
                )
            if (
                end_timestamp_us is None
                or stop_after_migration_timestamp_us >= end_timestamp_us
            ):
                raise ValueError(
                    "migration-only terminal boundary must precede the requested run end"
                )
            if stop_after_migration_timestamp_us < resolved_warmup_end_timestamp_us:
                raise ValueError(
                    "migration-only terminal boundary cannot precede warm-up"
                )
            if decision_coordinate == "wall_clock":
                if (
                    stop_after_migration_timestamp_us
                    - resolved_warmup_end_timestamp_us
                ) % (scheduling_interval_seconds * 1_000_000):
                    raise ValueError(
                        "migration-only terminal timestamp must be a scheduling boundary"
                    )
            elif profile_source is None or (
                profile_source.next_decision_timestamp_us(
                    stop_after_migration_timestamp_us - 1
                )
                != stop_after_migration_timestamp_us
            ):
                raise ValueError(
                    "migration-only terminal timestamp must be a logical profile boundary"
                )
        has_replay_prefix = (
            replay_prefix_state_out is not None
            or replay_prefix_state_in is not None
        )
        if has_replay_prefix and not replay_prefix_state_identity:
            raise ValueError("replay-prefix SSD state reuse requires an identity")
        if has_replay_prefix and prefix_end_us is None:
            raise ValueError("replay-prefix SSD state reuse requires a boundary")
        if replay_prefix_duration_seconds is not None:
            if replay_prefix_duration_seconds < warmup_duration_seconds:
                raise ValueError("replay prefix cannot end before warm-up")
            if replay_prefix_duration_seconds % scheduling_interval_seconds != 0:
                raise ValueError(
                    "replay-prefix duration must be a multiple of the scheduling interval"
                )
        if prefix_end_us is not None:
            if prefix_end_us < resolved_warmup_end_timestamp_us:
                raise ValueError("replay prefix cannot end before warm-up")
            if end_timestamp_us is not None and prefix_end_us > end_timestamp_us:
                raise ValueError("replay prefix cannot end after the run")
            if decision_coordinate != "wall_clock":
                if profile_source is None or (
                    profile_source.next_decision_timestamp_us(prefix_end_us - 1)
                    != prefix_end_us
                ):
                    raise ValueError(
                        "logical replay prefix must coincide with a profile boundary"
                    )
        if (
            replay_prefix_state_out is not None
            and migration_policy.name != "no_migration"
        ):
            raise ValueError(
                "replay-prefix SSD snapshots must be produced by no_migration"
            )
        if native_router is not None and end_timestamp_us is None:
            raise ValueError("native global trace routing requires end_timestamp_us")
        if native_router is not None and not isinstance(
            admission_policy,
            RoundRobinAdmissionPolicy,
        ):
            raise ValueError("native global trace routing requires Round-Robin D1")
        self.trace_path = Path(trace_path)
        self.catalog = GlobalTraceCatalog.load(
            trace_manifest_path,
            segment_size_gb=segment_size_gb,
            trace_path=self.trace_path,
        )
        self.devices = tuple(devices)
        self.start_timestamp_us = start_timestamp_us
        self.end_timestamp_us = end_timestamp_us
        self.warmup_end_timestamp_us = resolved_warmup_end_timestamp_us
        self.warmup_duration_us = (
            resolved_warmup_end_timestamp_us - start_timestamp_us
        )
        self.scheduling_interval_us = scheduling_interval_seconds * 1_000_000
        self.decision_coordinate = decision_coordinate
        self.profile_horizon_seconds = profile_horizon_seconds
        self.admission_policy = admission_policy
        self.migration_policy = migration_policy
        self.first_migration_timestamp_us = start_timestamp_us + first_migration_delay_seconds * 1_000_000
        if (
            profile_source is not None
            and not migration_policy.requires_profiles
            and getattr(profile_source, "supplies_profiles", True)
        ):
            raise ValueError(
                "a profile source was supplied to a migration policy that does "
                "not consume profiles"
            )
        self.profile_source = profile_source
        self.role_generator = role_generator
        if role_activation_gate is not None and role_generator is None:
            raise ValueError("a role activation gate requires a role generator")
        self.role_activation_gate = role_activation_gate
        self.role_activation_decision: RoleActivationDecision | None = None
        self.role_catalog: RoleCatalog | None = None
        if self.profile_source is None and migration_policy.requires_profiles:
            self.profile_source = OnlineSegmentProfiler(
                horizon_seconds=profile_horizon_seconds,
                min_completed_intervals=min_completed_intervals,
            )
        if self.profile_source is not None and (
            getattr(self.profile_source, "horizon_seconds", None)
            != profile_horizon_seconds
        ):
            raise ValueError("profile source horizon does not match runner horizon")
        if (
            native_router is not None
            and self.profile_source is not None
            and self.profile_source.observes_host_writes
        ):
            raise ValueError(
                "native global trace routing does not support online profile observation"
            )
        self.native_router = native_router
        actual_burst_lookback = (
            profile_horizon_seconds
            if burst_lookback_seconds is None
            else burst_lookback_seconds
        )
        if burst_bucket_seconds <= 0:
            raise ValueError("burst_bucket_seconds must be positive")
        self.temporal_load_bucket_seconds = burst_bucket_seconds
        self.burst_tracker = (
            HostWriteBurstTracker(
                bucket_seconds=burst_bucket_seconds,
                lookback_seconds=actual_burst_lookback,
            )
            if (
                migration_policy.requires_burst_history
                or replay_prefix_requires_burst_history
            )
            else None
        )
        self.state = ClusterState(
            devices=self.devices,
            segments={},
            assignments={},
            guardrails=guardrails,
        )
        self.ssd_pool = ssd_pool or CheckpointedSSDPool(
            devices=self.devices,
            base_config=simulator_config,
            state_dir=state_dir,
            max_workers=max_workers,
            min_free_bytes=min_free_bytes,
            host_memory_reserve_bytes=host_memory_reserve_bytes,
            initial_worker_memory_bytes=initial_worker_memory_bytes,
            live_count_layout={
                volume_id: layout.segment_count
                for volume_id, layout in self.catalog.volumes.items()
            },
        )
        self.replay_prefix_end_timestamp_us = prefix_end_us
        self.replay_prefix_state_out = (
            Path(replay_prefix_state_out)
            if replay_prefix_state_out is not None
            else None
        )
        self.replay_prefix_state_in = (
            Path(replay_prefix_state_in)
            if replay_prefix_state_in is not None
            else None
        )
        self.replay_prefix_state_identity = replay_prefix_state_identity
        self.consume_replay_prefix_state = consume_replay_prefix_state
        self.stop_after_migration_timestamp_us = (
            stop_after_migration_timestamp_us
        )
        self.progress_callback = progress_callback
        if (
            self.replay_prefix_state_out is not None
            and self.replay_prefix_state_out.exists()
        ):
            raise ValueError(
                f"replay-prefix SSD snapshot output already exists: "
                f"{self.replay_prefix_state_out}"
            )
        self._replay_prefix_snapshot_metadata = (
            CheckpointedSSDPool.validate_snapshot(
                self.replay_prefix_state_in,
                expected_identity=str(self.replay_prefix_state_identity),
                expected_ssd_ids=[device.ssd_id for device in self.devices],
            )
            if self.replay_prefix_state_in is not None
            else None
        )
        self._arrived_volumes: set[int] = set()
        self.capacity_limits_by_ssd = (
            self.ssd_pool.capacity_contracts(planned_live_data_capacity_blocks)
            if migration_policy.requires_capacity_limits else None
        )
        self._last_complete_timestamp_us = start_timestamp_us
        self._last_complete_mapping: dict[str, int] = {}
        self._last_complete_admission_cursor = getattr(admission_policy, "cursor", None)
        self._committed_migration_pages = 0
        self._committed_migration_batches = 0
        self._last_execution_plan: MigrationPlan | None = None

    def _report_progress(self, stage: str, **payload: object) -> None:
        if self.progress_callback is not None:
            self.progress_callback({"stage": stage, **payload})

    @staticmethod
    def _assignment_fingerprint(assignments: Mapping[str, int]) -> str:
        digest = hashlib.sha256()
        for segment_id, ssd_id in sorted(assignments.items()):
            digest.update(segment_id.encode("utf-8"))
            digest.update(b"\t")
            digest.update(str(ssd_id).encode("ascii"))
            digest.update(b"\n")
        return digest.hexdigest()

    @staticmethod
    def _replay_prefix_epoch_reference(
        epoch: ClusterEpochResult,
    ) -> dict[str, object]:
        return {
            key: value
            for key, value in epoch.to_dict().items()
            if key in {
                "epoch_index",
                "start_timestamp_us",
                "end_timestamp_us",
                "examined_request_records",
                "request_records",
                "dropped_out_of_capacity_request_records",
                "dropped_out_of_capacity_host_write_blocks",
                "host_write_blocks",
                "arrived_volumes",
                "admitted_segments",
                "host_phase_by_ssd",
            }
        }

    def _reused_replay_prefix_host_phase(
        self,
        *,
        epoch_index: int,
        observed: Mapping[str, object],
    ) -> dict[int, dict[str, int | bool]]:
        metadata = self._replay_prefix_snapshot_metadata
        rows = metadata.get("prefix_epochs") if metadata is not None else None
        if not isinstance(rows, list) or epoch_index >= len(rows):
            raise ValueError("replay-prefix SSD snapshot lacks epoch accounting")
        reference = rows[epoch_index]
        if not isinstance(reference, dict):
            raise ValueError("replay-prefix SSD snapshot epoch accounting is invalid")
        for key, value in observed.items():
            if reference.get(key) != value:
                raise ValueError(
                    f"replay-prefix SSD snapshot {key} does not match routed replay"
                )
        raw_phase = reference.get("host_phase_by_ssd")
        if not isinstance(raw_phase, dict):
            raise ValueError("replay-prefix SSD snapshot lacks host phase metrics")
        phase: dict[int, dict[str, int | bool]] = {}
        for raw_ssd_id, raw_metrics in raw_phase.items():
            if not isinstance(raw_metrics, dict):
                raise ValueError("replay-prefix SSD snapshot host metrics are invalid")
            try:
                ssd_id = int(raw_ssd_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("replay-prefix SSD snapshot SSD id is invalid") from exc
            metrics: dict[str, int | bool] = {}
            for key, value in raw_metrics.items():
                valid_value = (
                    type(value) is bool
                    if key == "phase_counts_valid"
                    else type(value) is int
                )
                if not isinstance(key, str) or not valid_value:
                    raise ValueError("replay-prefix SSD snapshot host metrics are invalid")
                metrics[key] = value
            phase[ssd_id] = metrics
        if not set(phase).issubset({device.ssd_id for device in self.devices}):
            raise ValueError(
                "replay-prefix SSD snapshot host metrics reference an unknown SSD"
            )
        return phase

    def _reused_replay_prefix_live_pages(
        self,
        epoch_index: int,
    ) -> dict[str, int]:
        metadata = self._replay_prefix_snapshot_metadata
        raw_by_epoch = (
            metadata.get("planning_live_pages_by_epoch")
            if metadata is not None
            else None
        )
        raw = (
            raw_by_epoch.get(str(epoch_index))
            if isinstance(raw_by_epoch, dict)
            else None
        )
        if not isinstance(raw, dict):
            raise ValueError(
                "replay-prefix SSD snapshot lacks planning live-page counts "
                f"for epoch {epoch_index}"
            )
        result: dict[str, int] = {}
        for segment_id, value in raw.items():
            if not isinstance(segment_id, str) or type(value) is not int or value < 0:
                raise ValueError(
                    "replay-prefix SSD snapshot has invalid planning live-page counts"
                )
            result[segment_id] = value
        return result

    def _admit_volume(self, compact_volume_id: int) -> list[AdmissionDecision]:
        layout = self.catalog.volume(compact_volume_id)
        segments = tuple(layout.segment_specs())
        if isinstance(self.admission_policy, RoundRobinAdmissionPolicy):
            decisions = list(self.admission_policy.admit_many(
                AdmissionContext(self.state),
                segments,
            ))
            self.state = self.state.with_admissions(
                segments,
                tuple(decision.target_ssd_id for decision in decisions),
            )
        else:
            decisions = []
            for segment in segments:
                decision = self.admission_policy.admit(
                    AdmissionContext(self.state),
                    segment,
                )
                self.state = self.state.with_assignment(
                    segment,
                    decision.target_ssd_id,
                )
                decisions.append(decision)
        self._arrived_volumes.add(compact_volume_id)
        return decisions

    def _apply_native_admissions(self, routed: NativeRouteResult) -> None:
        """Replay native arrival order through the authoritative D1 policy."""

        if not isinstance(self.admission_policy, RoundRobinAdmissionPolicy):
            raise RuntimeError("native admissions require Round-Robin D1")
        pending_segments = []
        expected_targets = []
        admitted_volume_ids = []
        for admission in routed.admissions:
            if admission.compact_volume_id in self._arrived_volumes:
                raise RuntimeError("native route re-admitted an existing Volume")
            segments = tuple(
                self.catalog.volume(admission.compact_volume_id).segment_specs()
            )
            if len(segments) != len(admission.assignments):
                raise RuntimeError("native route admission Segment count differs")
            pending_segments.extend(segments)
            expected_targets.extend(admission.assignments)
            admitted_volume_ids.append(admission.compact_volume_id)
        decisions = self.admission_policy.admit_many(
            AdmissionContext(self.state),
            pending_segments,
        )
        actual = tuple(decision.target_ssd_id for decision in decisions)
        if actual != tuple(expected_targets):
            raise RuntimeError(
                "native route Round-Robin admission differs from Python policy"
            )
        self.state = self.state.with_admissions(pending_segments, actual)
        self._arrived_volumes.update(admitted_volume_ids)
        if self.admission_policy.cursor != routed.next_admission_cursor:
            raise RuntimeError("native route admission cursor differs from Python policy")

    def _plan_migration(
        self,
        *,
        have_future_requests: bool,
        snapshot: ProfileSnapshot,
        burst_snapshot: HostWriteBurstSnapshot | None,
        epoch_index: int,
        replay_prefix_live_pages: Mapping[str, int] | None = None,
        decision_live_pages: Mapping[str, int] | None = None,
        migration_allowed: bool = True,
    ) -> tuple[
        MigrationPlan,
        Mapping[int, Sequence[LivePageExtent]] | None,
        dict[str, float],
    ]:
        role_activation_gate = getattr(self, "role_activation_gate", None)
        role_activation_decision = getattr(self, "role_activation_decision", None)
        if role_activation_gate is not None and (
            role_activation_decision is None
            or not role_activation_decision.migration_allowed
        ):
            skipped = (
                "role_refresh_pending"
                if role_activation_decision is not None
                and role_activation_decision.activated
                and role_activation_decision.refresh_pending
                else "role_catalog_not_active"
            )
            return (
                MigrationPlan(
                    policy=self.migration_policy.name,
                    diagnostics={
                        "skipped": skipped,
                        "role_activation": (
                            role_activation_decision.to_dict()
                            if role_activation_decision is not None
                            else None
                        ),
                    },
                ),
                None,
                {"live_page_count": 0.0, "planner": 0.0},
            )
        if not have_future_requests:
            return (
                MigrationPlan(
                    policy=self.migration_policy.name,
                    diagnostics={"skipped": "no_future_requests"},
                ),
                None,
                {"live_page_count": 0.0, "planner": 0.0},
            )
        if self.capacity_limits_by_ssd is None and self.migration_policy.requires_profiles and not any(
            segment.profile is not None
            for segment in self.state.segments.values()
        ):
            return (
                MigrationPlan(
                    policy=self.migration_policy.name,
                    diagnostics={"skipped": "no_eligible_profiles"},
                ),
                None,
                {"live_page_count": 0.0, "planner": 0.0},
            )
        live_pages = None
        live_extents = None
        live_page_count_started = time.perf_counter()
        self._report_progress(
            "live_page_count_started",
            epoch=epoch_index,
            reused_prefix_counts=replay_prefix_live_pages is not None,
        )
        if self.migration_policy.requires_live_page_costs:
            if decision_live_pages is not None:
                live_pages = decision_live_pages
            elif replay_prefix_live_pages is not None:
                live_pages = replay_prefix_live_pages
            elif getattr(self.ssd_pool, "live_count_layout", None) is not None:
                live_pages = count_native_live_pages_by_segment(
                    self.state,
                    live_counts_by_ssd=self.ssd_pool.live_counts(),
                    catalog=self.catalog,
                )
            else:
                live_extents = self.ssd_pool.live_extents()
                live_pages = count_live_pages_by_segment(
                    self.state,
                    live_extents_by_ssd=live_extents,
                    catalog=self.catalog,
                )
        live_page_count_seconds = time.perf_counter() - live_page_count_started
        self._report_progress(
            "live_page_count_completed",
            epoch=epoch_index,
            seconds=live_page_count_seconds,
        )
        planner_started = time.perf_counter()
        self._report_progress("migration_planner_started", epoch=epoch_index)
        try:
            context = MigrationContext(
                state=self.state,
                profile_evidence=snapshot.evidence,
                host_burst_snapshot=burst_snapshot,
                live_pages_by_segment=live_pages,
                decision_timestamp_us=snapshot.decision_timestamp_us,
                epoch_index=epoch_index,
                capacity_limits_by_ssd=self.capacity_limits_by_ssd,
                scheduling_interval_us=self.scheduling_interval_us,
                retention_batch=snapshot.retention_batch,
                role_catalog=getattr(self, "role_catalog", None),
                component_decision=snapshot.component_decision,
                migration_allowed=(migration_allowed and snapshot.decision_timestamp_us >= self.first_migration_timestamp_us),
            )
            plan = self.migration_policy.plan(context)
            if not context.migration_allowed and plan.moves:
                reason = (
                    "planned migration before the prefix boundary"
                    if not migration_allowed else "planned migration before the first allowed migration boundary"
                )
                raise RuntimeError(reason)
        except Exception as exc:
            self._record_failure("planning_infeasible", snapshot.decision_timestamp_us, exc)
            raise
        planner_seconds = time.perf_counter() - planner_started
        self._report_progress(
            "migration_planner_completed",
            epoch=epoch_index,
            seconds=planner_seconds,
            planned_moves=len(plan.moves),
        )
        return (
            plan,
            live_extents,
            {
                "live_page_count": live_page_count_seconds,
                "planner": planner_seconds,
            },
        )

    def _update_role_catalog(
        self,
        *,
        snapshot: ProfileSnapshot,
        known_segment_ids: set[str],
    ) -> None:
        """Publish initially, then only after active-load drift restabilizes."""

        if self.role_generator is None:
            return
        role_request = snapshot.role_generation_request
        if role_request is None:
            if self.role_activation_gate is None:
                raise ValueError(
                    "configured role generator requires the profile source "
                    "to publish a RoleGenerationRequest"
                )
            # Logical schedulers may run between non-overlapping profile closes.
            # Reuse the last activation state without counting a duplicate window.
            return
        if set(role_request.segment_ids) != known_segment_ids:
            raise ValueError(
                "role generation request must cover the complete current "
                "resident Segment population"
            )
        if (
            role_request.representation_id == "turnover-risk-set-band10-v1"
            and role_request.metadata.get("live_pages_source")
            != "checkpoint_exact"
        ):
            raise ValueError(
                "online turnover role generation requires checkpoint-exact live pages"
            )
        if (
            role_request.decision_timestamp_us is not None
            and role_request.decision_timestamp_us
            != snapshot.decision_timestamp_us
        ):
            raise ValueError(
                "role generation request and profile snapshot refer to "
                "different decisions"
            )

        if self.role_activation_gate is not None:
            decision = self.role_activation_gate.evaluate(role_request)
            self.role_activation_decision = decision
            self._report_progress(
                "role_activation_evaluated",
                **decision.to_dict(),
            )
            if not decision.publish_catalog:
                return
        else:
            decision = None

        if (
            self.role_catalog is not None
            and self.role_catalog.snapshot_id == role_request.snapshot_id
            and self.role_catalog.representation_id
            == role_request.representation_id
        ):
            return
        catalog = self.role_generator.generate(role_request)
        if decision is not None:
            catalog = replace(
                catalog,
                diagnostics={
                    **dict(catalog.diagnostics),
                    "activation": decision.to_dict(),
                },
            )
        self.role_catalog = catalog
        self._report_progress(
            "role_catalog_published",
            snapshot_id=catalog.snapshot_id,
            enabled_role_count=len(catalog.roles),
            specialized_device_count=sum(
                role.device_count for role in catalog.roles
            ),
            neutral_device_count=catalog.neutral.device_count,
        )

    def _execute_migration_round(self, plan, directory, *, live_extents_by_ssd=None, timestamp_us=0):
        """Plan a dependent follow-up only after the first physical commit."""
        migration_output = self._execute_migration(
            plan,
            directory,
            live_extents_by_ssd=live_extents_by_ssd,
            timestamp_us=timestamp_us,
        )
        completed_plan = self._last_execution_plan or plan
        continuation_started = time.perf_counter()
        continuation = self.migration_policy.plan_continuation(
            state=self.state, timestamp_us=timestamp_us,
            completed_plan=completed_plan,
        )
        self._continuation_planner_seconds = time.perf_counter() - continuation_started
        if continuation is not None:
            limit = self.migration_policy.max_epoch_execution_batches
            batches = len(completed_plan.execution_batches or ()) + len(continuation.execution_batches or ())
            if limit is not None and batches > limit:
                raise RuntimeError('continuation exceeds shared epoch execution batch budget')
            combined = completed_plan.moves + continuation.moves
            if len({m.segment_id for m in combined}) != len(combined):
                raise RuntimeError('continuation moved a Segment twice in one epoch')
            following_dir = directory / 'committed-followup'
            following_dir.mkdir()
            following_output = self._execute_migration(
                continuation, following_dir, timestamp_us=timestamp_us)
            from weave.cluster.migration_round import merge_migration_outputs
            migration_output = merge_migration_outputs((migration_output, following_output))
            following_plan = self._last_execution_plan or continuation
            combined = completed_plan.moves + following_plan.moves
            self._last_execution_plan = MigrationPlan(
                policy=plan.policy, moves=combined,
                execution_batches=(completed_plan.execution_batches or ()) + (following_plan.execution_batches or ()),
                diagnostics={**completed_plan.diagnostics,
                    'after':following_plan.diagnostics.get('after'),
                    'volume_spread':following_plan.diagnostics.get('volume_spread'),
                    'outside_class':following_plan.diagnostics.get('outside_class'),
                    'constraints_satisfied':following_plan.diagnostics.get('constraints_satisfied'),
                    'execution_stages':[{'stage':completed_plan.diagnostics.get('evidence_stage','initial'), 'diagnostics':completed_plan.diagnostics},
                                        {'stage':following_plan.diagnostics.get('evidence_stage','continuation'),'diagnostics':following_plan.diagnostics}],
                    'execution':{'status':'committed','planned_moves':len(combined),
                        'committed_moves':len(combined),'committed_pages':sum(m.estimated_live_pages for m in combined),
                        'batch_count':batches,'delayed_moves':0,'delayed_pages':0,
                        'batches':completed_plan.diagnostics.get('execution',{}).get('batches',[])
                                  +following_plan.diagnostics.get('execution',{}).get('batches',[])}})
        return migration_output

    def _execute_migration(
        self,
        plan: MigrationPlan,
        directory: Path,
        *,
        live_extents_by_ssd: Mapping[int, Sequence[LivePageExtent]] | None = None,
        timestamp_us: int = 0,
    ) -> tuple:
        self._last_execution_plan = plan
        if not plan.moves:
            self._last_execution_plan = replace(plan, diagnostics={
                **plan.diagnostics,
                "execution": {
                    "status": "no_action_required", "planned_moves": 0,
                    "scheduled_moves": 0, "scheduled_pages": 0,
                    "delayed_moves": 0, "delayed_pages": 0,
                    "committed_moves": 0, "committed_pages": 0,
                    "batch_count": 0, "batches": [],
                },
            })
            return 0, 0, {}, {}, 0.0, 0.0, {}
        if self.capacity_limits_by_ssd is None:
            if plan.execution_batches is not None:
                raise RuntimeError("explicit migration batches require exact execution capacity limits")
            return self._execute_migration_batch(
                plan, directory, live_extents_by_ssd=live_extents_by_ssd,
                timestamp_us=timestamp_us,
            )
        live = self._current_live_pages()
        schedule = build_migration_batches(
            self.state, plan, live_pages_by_segment=live,
            execution_limits_by_ssd={ssd: c.execution_pages for ssd, c in self.capacity_limits_by_ssd.items()},
            planned_limits_by_ssd={ssd: c.planned_pages for ssd, c in self.capacity_limits_by_ssd.items()},
            enforce_nominal_capacity=self.migration_policy.enforces_nominal_capacity,
        )
        limit = self.migration_policy.max_epoch_execution_batches
        if limit is not None and len(schedule.batches) > limit:
            raise RuntimeError("migration plan exceeds the shared epoch execution batch budget")
        scheduled_moves = tuple(
            move for batch in schedule.batches for move in batch.moves
        )
        selected_paths: Mapping[int, Path] | None = None
        selection_segment_ids: tuple[str, ...] | None = None
        selection_metrics: Mapping[int, Mapping[str, int | str]] = {}
        selection_seconds = 0.0
        if scheduled_moves:
            selection_plan = MigrationPlan(plan.policy, scheduled_moves)
            selection_dir = directory / "migration-selection"
            selection_dir.mkdir()
            self._report_progress(
                "migration_selection_started",
                moves=len(scheduled_moves),
                source_ssds=len({move.source_ssd_id for move in scheduled_moves}),
                physical_batches=len(schedule.batches),
            )
            selection_started = time.perf_counter()
            (
                selected_paths,
                selection_segment_ids,
                selection_metrics,
            ) = self._prepare_migration_selection(selection_plan, selection_dir)
            selection_seconds = time.perf_counter() - selection_started
            self._report_progress(
                "migration_selection_completed",
                moves=len(scheduled_moves),
                source_ssds=len(selected_paths),
                seconds=selection_seconds,
            )
        completed = []
        outputs = []
        for index, batch in enumerate(schedule.batches):
            observed = {ssd: 0 for ssd in self.capacity_limits_by_ssd}
            for sid, pages in self._current_live_pages().items():
                observed[self.state.assignments[sid]] += pages
            expected = {
                int(ssd): pages for ssd, pages in
                batch.diagnostics["execution_batch"]["live_pages_before"].items()
            }
            if observed != expected:
                raise RuntimeError("migration batch checkpoint counts differ from the execution ledger")
            batch.diagnostics["execution_batch"]["index"] = index
            batch_dir = directory / f"migration-batch-{index:04d}"
            batch_dir.mkdir()
            self._report_progress(
                "migration_batch_started",
                batch=index,
                batch_count=len(schedule.batches),
                moves=len(batch.moves),
            )
            batch_started = time.perf_counter()
            output = self._execute_migration_batch(
                batch,
                batch_dir,
                timestamp_us=timestamp_us,
                selected_extent_paths_by_ssd=selected_paths,
                selection_segment_ids=selection_segment_ids,
                checkpoint_selection_metrics=(
                    selection_metrics if index == 0 else {}
                ),
                checkpoint_selection_seconds=(
                    selection_seconds if index == 0 else 0.0
                ),
            )
            self._report_progress(
                "migration_batch_completed",
                batch=index,
                batch_count=len(schedule.batches),
                moves=len(batch.moves),
                seconds=time.perf_counter() - batch_started,
            )
            completed.extend(batch.moves)
            outputs.append(output)
            self.migration_policy.commit_moves(
                batch.moves, state=self.state, timestamp_us=timestamp_us,
            )
        diagnostics = dict(plan.diagnostics)
        diagnostics["execution"] = {
            **schedule.to_dict(),
            "status": "partially_committed" if schedule.delayed_moves else "committed",
            "committed_moves": len(completed),
            "committed_pages": sum(move.estimated_live_pages for move in completed),
            "batches": [batch.diagnostics["execution_batch"] for batch in schedule.batches],
            "committed_live_pages_by_ssd": {
                str(ssd): sum(pages for sid, pages in live.items() if self.state.assignments[sid] == ssd)
                for ssd in self.capacity_limits_by_ssd
            },
        }
        if hasattr(self.migration_policy, "foreign_residences"):
            diagnostics["committed_foreign_residences"] = {
                sid: record.to_dict()
                for sid, record in self.migration_policy.foreign_residences.items()
            }
        if schedule.delayed_moves:
            diagnostics["status"] = "execution_deferred"
        self._last_execution_plan = MigrationPlan(
            policy=plan.policy, moves=tuple(completed), diagnostics=diagnostics,
            execution_batches=tuple(tuple(move.segment_id for move in batch.moves) for batch in schedule.batches),
        )
        return merge_migration_outputs(outputs)

    def _current_live_pages(self) -> dict[str, int]:
        if getattr(self.ssd_pool, "live_count_layout", None) is not None:
            return count_native_live_pages_by_segment(
                self.state, live_counts_by_ssd=self.ssd_pool.live_counts(), catalog=self.catalog,
            )
        return count_live_pages_by_segment(
            self.state, live_extents_by_ssd=self.ssd_pool.live_extents(), catalog=self.catalog,
        )

    def _record_failure(self, phase: str, timestamp_us: int, error: Exception) -> None:
        payload = {
            "schema": "wasp-cluster-failure-v1", "phase": phase,
            "failure_kind": (
                f"{phase}_overflow" if "max_admissible_wss" in str(error)
                else f"{phase}_failed"
            ),
            "attempted_timestamp_us": timestamp_us,
            "last_complete_timestamp_us": self._last_complete_timestamp_us,
            "error": str(error), "resumable": False,
            "last_complete_mapping": self._last_complete_mapping,
            "last_complete_mapping_semantics": "logical_diagnostic_boundary_not_a_resume_checkpoint",
            "state_directory_reusable": False,
            "last_complete_admission_cursor": self._last_complete_admission_cursor,
            "committed_migration_pages": self._committed_migration_pages,
            "committed_migration_batches": self._committed_migration_batches,
            "attempted_mapping": dict(self.state.assignments),
            "capacity_contract": {
                str(ssd): contract.to_dict()
                for ssd, contract in (self.capacity_limits_by_ssd or {}).items()
            },
        }
        target = self.ssd_pool.state_dir / "last-failure.json"
        temporary = target.with_suffix(".json.writing")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temporary.replace(target)

    def _remember_complete_state(self, timestamp_us: int) -> None:
        self._last_complete_timestamp_us = timestamp_us
        self._last_complete_mapping = dict(self.state.assignments)
        self._last_complete_admission_cursor = getattr(self.admission_policy, "cursor", None)

    def _advance_phase(
        self,
        event_paths: Mapping[int, Path | Sequence[Path]],
        *,
        phase: str,
        timestamp_us: int,
        expected_totals: Mapping[str, int] | None = None,
        **kwargs,
    ) -> dict:
        def validate_totals(metrics) -> None:
            for key, expected in (expected_totals or {}).items():
                actual = sum(row.get(key, 0) for row in metrics.values())
                if actual != expected:
                    raise RuntimeError(f"{phase} conservation failed: {key} expected={expected} actual={actual}")

        try:
            if isinstance(self.ssd_pool, CheckpointedSSDPool):
                kwargs["stage"] = phase
                kwargs["barrier_validator"] = validate_totals
            metrics = self.ssd_pool.advance(event_paths, **kwargs)
            validate_totals(metrics)
            return metrics
        except Exception as exc:
            self._record_failure(phase, timestamp_us, exc)
            raise RuntimeError(f"{phase} failed at {timestamp_us}: {exc}") from exc

    def _execute_migration_batch(
        self,
        plan: MigrationPlan,
        directory: Path,
        *,
        live_extents_by_ssd: (
            Mapping[int, Sequence[LivePageExtent]] | None
        ) = None,
        timestamp_us: int = 0,
        selected_extent_paths_by_ssd: Mapping[int, Path] | None = None,
        selection_segment_ids: Sequence[str] | None = None,
        checkpoint_selection_metrics: (
            Mapping[int, Mapping[str, int | str]] | None
        ) = None,
        checkpoint_selection_seconds: float = 0.0,
    ) -> tuple[
        int,
        int,
        dict[int, dict[str, int | bool]],
        dict[int, dict[str, int | float | str]],
        float,
        float,
        dict[str, int | float],
    ]:
        if not plan.moves:
            return 0, 0, {}, {}, 0.0, 0.0, {}
        del live_extents_by_ssd
        materialization_started = time.perf_counter()
        if selected_extent_paths_by_ssd is None:
            (
                selected_extent_paths,
                selection_segment_ids,
                selection_by_ssd,
            ) = self._prepare_migration_selection(plan, directory)
        else:
            selected_extent_paths = dict(selected_extent_paths_by_ssd)
            selection_by_ssd = dict(checkpoint_selection_metrics or {})
        materialized = materialize_migration_event_files(
            self.state,
            plan,
            selected_extent_paths_by_ssd=selected_extent_paths,
            output_directory=directory,
            selection_segment_ids=selection_segment_ids,
        )
        event_paths = dict(materialized.event_paths)
        if self.capacity_limits_by_ssd is not None and any(
            materialized.live_pages_by_segment.get(move.segment_id) != move.estimated_live_pages
            for move in plan.moves
        ):
            raise RuntimeError("migration exact extent counts differ from planning live counts")
        materialization_seconds = (
            time.perf_counter() - materialization_started
            + checkpoint_selection_seconds
        )
        ssd_started = time.perf_counter()
        phase_metrics = self._advance_phase(
            event_paths,
            phase="migration", timestamp_us=timestamp_us,
            expected_totals={
                "migration_write_blocks": materialized.migration_write_blocks,
                "invalidated_pages": materialized.invalidated_pages,
            },
            emit_live_pages=(
                self.migration_policy.name != "no_migration"
                and getattr(self.ssd_pool, "live_count_layout", None) is None
            ),
            emit_live_counts=self.migration_policy.requires_live_page_costs,
        )
        ssd_seconds = time.perf_counter() - ssd_started
        timing_metrics = dict(self.ssd_pool.last_timing_by_ssd)
        scheduler_metrics = dict(self.ssd_pool.last_scheduler_diagnostics)
        metadata_entries_scanned = sum(
            int(metrics["metadata_entries_scanned"])
            for metrics in selection_by_ssd.values()
        )
        selected_live_pages = sum(
            int(metrics["selected_live_pages"])
            for metrics in selection_by_ssd.values()
        )
        scheduler_metrics.update(materialized.io_metrics)
        scheduler_metrics.update({
            "selected_checkpoint_scan_bytes": sum(
                int(metrics["checkpoint_read_bytes"])
                for metrics in selection_by_ssd.values()
            ),
            "selected_extent_write_bytes": sum(
                int(metrics["selected_extent_write_bytes"])
                for metrics in selection_by_ssd.values()
            ),
            "selection_input_write_bytes": sum(
                int(metrics["selection_input_bytes"])
                for metrics in selection_by_ssd.values()
            ),
            "metadata_entries_scanned": metadata_entries_scanned,
            "selected_live_pages": selected_live_pages,
            "selected_to_scanned_ratio": (
                selected_live_pages / metadata_entries_scanned
                if metadata_entries_scanned
                else 0.0
            ),
        })
        actual_migration = sum(
            metrics.get("migration_write_blocks", 0)
            for metrics in phase_metrics.values()
        )
        actual_invalidated = sum(
            metrics.get("invalidated_pages", 0)
            for metrics in phase_metrics.values()
        )
        if (
            actual_migration != materialized.migration_write_blocks
            or actual_invalidated != materialized.invalidated_pages
        ):
            raise RuntimeError(
                "migration page conservation failed at SSD barrier"
            )
        self.state = apply_migration_plan(self.state, plan)
        self._committed_migration_pages += actual_migration
        self._committed_migration_batches += 1
        self._remember_complete_state(timestamp_us)
        return (
            actual_migration,
            actual_invalidated,
            phase_metrics,
            timing_metrics,
            materialization_seconds,
            ssd_seconds,
            scheduler_metrics,
        )

    def _prepare_migration_selection(
        self,
        plan: MigrationPlan,
        directory: Path,
    ) -> tuple[
        dict[int, Path],
        tuple[str, ...],
        dict[int, dict[str, int | str]],
    ]:
        """Scan every source checkpoint once for a complete migration round."""

        layouts_by_volume_id = {
            layout.volume_id: layout
            for layout in self.catalog.volumes.values()
        }
        selections_by_source: dict[
            int, list[tuple[int, int, int, int]]
        ] = {}
        for move_index, move in enumerate(plan.moves):
            segment = self.state.segments[move.segment_id]
            try:
                layout = layouts_by_volume_id[segment.volume_id]
            except KeyError as exc:
                raise RuntimeError(
                    f"migration Segment {move.segment_id} has no trace layout"
                ) from exc
            if layout.segment_id(segment.segment_index) != move.segment_id:
                raise RuntimeError(
                    f"migration Segment identity is inconsistent: "
                    f"{move.segment_id}"
                )
            selections_by_source.setdefault(move.source_ssd_id, []).append((
                move_index,
                layout.compact_volume_id,
                segment.segment_index,
                layout.segment_count,
            ))
        selected = self.ssd_pool.extract_selected_live_extents(
            selections_by_source,
            output_directory=directory,
        )
        return (
            selected,
            tuple(move.segment_id for move in plan.moves),
            dict(self.ssd_pool.last_checkpoint_selection_by_ssd),
        )

    def run(
        self,
        *,
        epoch_callback: EpochCallback | None = None,
        temporal_load_callback: HostWriteWindowCallback | None = None,
    ) -> OnlineClusterRunResult:
        cursor = (
            None
            if self.native_router is not None
            else GlobalTraceCursor(
                self.trace_path,
                start_timestamp_us=self.start_timestamp_us,
                time_index_path=self.catalog.time_index_path,
            )
        )
        if cursor is not None:
            if cursor.exhausted or cursor.next_timestamp_us is None:
                raise ValueError(
                    "global trace contains no write requests at or after start_time"
                )
            if (
                self.end_timestamp_us is not None
                and cursor.next_timestamp_us >= self.end_timestamp_us
            ):
                raise ValueError(
                    "global trace contains no write requests in [start_time, end_time)"
                )
        warmup_end_us = self.warmup_end_timestamp_us
        replay_prefix_end_us = self.replay_prefix_end_timestamp_us
        epoch_start_us = self.start_timestamp_us
        epochs = []
        planning_live_pages_by_epoch: dict[str, dict[str, int]] = {}
        prefix_route_cache_staging: Path | None = None
        if self.replay_prefix_state_out is not None and self.native_router is not None:
            prefix_route_cache_staging = (
                self.ssd_pool.state_dir / ".replay-prefix-route-cache.writing"
            )
            if prefix_route_cache_staging.exists():
                raise ValueError(
                    "SSD state directory contains an incomplete prefix route cache"
                )
            prefix_route_cache_staging.mkdir()
        epoch_index = 0
        cold_start_assignments: dict[str, int] | None = None
        last_replayed_timestamp_us: int | None = None
        temporal_load_tracker = SSDHostWriteWindowTracker(
            ssd_ids=tuple(device.ssd_id for device in self.devices),
            bucket_seconds=self.temporal_load_bucket_seconds,
            start_timestamp_us=self.start_timestamp_us,
            callback=temporal_load_callback,
        )

        while (
            epoch_start_us < self.end_timestamp_us
            if self.end_timestamp_us is not None
            else cursor is not None and not cursor.exhausted
        ):
            epoch_wall_started = time.perf_counter()
            source_boundary_us = (
                self.profile_source.next_decision_timestamp_us(epoch_start_us)
                if self.profile_source is not None
                and self.decision_coordinate != "wall_clock"
                else None
            )
            epoch_end_us = (
                source_boundary_us
                if source_boundary_us is not None
                else (
                    self.end_timestamp_us
                    if self.decision_coordinate != "wall_clock"
                    and self.end_timestamp_us is not None
                    else epoch_start_us + self.scheduling_interval_us
                )
            )
            if epoch_start_us < warmup_end_us:
                epoch_end_us = min(epoch_end_us, warmup_end_us)
            if self.end_timestamp_us is not None:
                epoch_end_us = min(epoch_end_us, self.end_timestamp_us)
            profile_decision_boundary = (
                self.profile_source is not None
                and (
                    self.decision_coordinate == "wall_clock"
                    or source_boundary_us == epoch_end_us
                )
            )
            is_warmup = epoch_end_us <= warmup_end_us
            reuse_replay_prefix = (
                self.replay_prefix_state_in is not None
                and replay_prefix_end_us is not None
                and epoch_end_us <= replay_prefix_end_us
            )
            prefix_cache_metadata = (
                self._replay_prefix_snapshot_metadata.get("native_route_prefix_cache")
                if self._replay_prefix_snapshot_metadata is not None
                else None
            )
            fast_forward_replay_prefix = (
                reuse_replay_prefix
                and self.native_router is not None
                and isinstance(prefix_cache_metadata, dict)
                and prefix_cache_metadata.get("schema")
                == "wasp-cluster-route-prefix-cache-v1"
            )
            with tempfile.TemporaryDirectory(
                prefix=f"cluster-epoch-{epoch_index:06d}-",
                dir=self.ssd_pool.state_dir,
            ) as raw_epoch_dir:
                epoch_dir = Path(raw_epoch_dir)
                event_paths: dict[int, Path] = {}
                examined_request_records = 0
                request_records = 0
                dropped_capacity_records = 0
                dropped_capacity_blocks = 0
                dropped_capacity_volume_ids: set[int] = set()
                host_write_blocks = 0
                arrived_volumes = 0
                admitted_segments = 0
                route_source_records_scanned = 0
                native_route_wall_seconds = 0.0
                host_route_mode = (
                    "native_prefix_cache_v1"
                    if fast_forward_replay_prefix
                    else (
                        self.native_router.name
                        if self.native_router is not None
                        else "python_v1"
                    )
                )
                host_replay_started = time.perf_counter()
                next_trace_timestamp_us: int | None
                if self.native_router is not None:
                    if not isinstance(
                        self.admission_policy,
                        RoundRobinAdmissionPolicy,
                    ):
                        raise RuntimeError("native routing lost Round-Robin D1")
                    if fast_forward_replay_prefix:
                        native_result = self.native_router.load_epoch_cache(
                            self.replay_prefix_state_in
                            / str(prefix_cache_metadata.get("directory"))
                            / f"epoch-{epoch_index:06d}",
                            catalog=self.catalog,
                            burst_tracker=self.burst_tracker,
                            temporal_load_tracker=temporal_load_tracker,
                        )
                    else:
                        native_result = self.native_router.route_epoch(
                            trace_path=self.trace_path,
                            catalog=self.catalog,
                            state=self.state,
                            devices=self.devices,
                            admission_cursor=self.admission_policy.cursor,
                            epoch_directory=epoch_dir,
                            start_timestamp_us=epoch_start_us,
                            end_timestamp_us=epoch_end_us,
                            emit_events=not reuse_replay_prefix,
                            burst_tracker=self.burst_tracker,
                            temporal_load_tracker=temporal_load_tracker,
                        )
                        if (
                            prefix_route_cache_staging is not None
                            and replay_prefix_end_us is not None
                            and epoch_end_us <= replay_prefix_end_us
                        ):
                            self.native_router.write_epoch_cache(
                                native_result,
                                epoch_directory=epoch_dir,
                                cache_directory=(
                                    prefix_route_cache_staging
                                    / f"epoch-{epoch_index:06d}"
                                ),
                            )
                    if (
                        epoch_index == 0
                        and native_result.examined_request_records == 0
                        and (
                            native_result.next_timestamp_us is None
                            or native_result.next_timestamp_us >= self.end_timestamp_us
                        )
                    ):
                        raise ValueError(
                            "global trace contains no write requests in the "
                            "configured time range"
                        )
                    self._apply_native_admissions(native_result)
                    event_paths.update(native_result.event_paths)
                    examined_request_records = (
                        native_result.examined_request_records
                    )
                    request_records = native_result.request_records
                    dropped_capacity_records = (
                        native_result.dropped_out_of_capacity_request_records
                    )
                    dropped_capacity_blocks = (
                        native_result.dropped_out_of_capacity_host_write_blocks
                    )
                    dropped_capacity_volume_ids.update(
                        native_result.dropped_out_of_capacity_volume_ids
                    )
                    host_write_blocks = native_result.host_write_blocks
                    arrived_volumes = native_result.arrived_volumes
                    admitted_segments = native_result.admitted_segments
                    route_source_records_scanned = (
                        native_result.source_records_scanned
                    )
                    native_route_wall_seconds = (
                        native_result.native_elapsed_seconds
                    )
                    last_replayed_timestamp_us = (
                        native_result.last_replayed_timestamp_us
                        if native_result.last_replayed_timestamp_us is not None
                        else last_replayed_timestamp_us
                    )
                    next_trace_timestamp_us = native_result.next_timestamp_us
                elif cursor is not None and cursor.next_timestamp_us is not None and (
                    cursor.next_timestamp_us < epoch_end_us
                ):
                    writers: dict[int, SSDEventWriter] = {}
                    with ExitStack() as stack:
                        for record in cursor.records_before(epoch_end_us):
                            examined_request_records += 1
                            if not self.catalog.request_within_capacity(record):
                                dropped_capacity_records += 1
                                dropped_capacity_blocks += len(
                                    sectors_to_4k_block_range(
                                        record.lba_sectors,
                                        record.length_sectors,
                                    )
                                )
                                dropped_capacity_volume_ids.add(
                                    record.compact_volume_id
                                )
                                continue
                            if record.compact_volume_id not in self._arrived_volumes:
                                decisions = self._admit_volume(
                                    record.compact_volume_id
                                )
                                arrived_volumes += 1
                                admitted_segments += len(decisions)
                            routed = self.catalog.route(record)
                            target_ssd = self.state.assignments[routed.segment_id]
                            if not reuse_replay_prefix and target_ssd not in writers:
                                event_path = (
                                    epoch_dir
                                    / f"ssd-{target_ssd:04d}.host.events"
                                )
                                event_paths[target_ssd] = event_path
                                writers[target_ssd] = stack.enter_context(
                                    SSDEventWriter(event_path)
                                )
                            if not reuse_replay_prefix:
                                writers[target_ssd].append(SSDEvent(
                                    "W",
                                    routed.compact_volume_id,
                                    routed.lba_4k,
                                    routed.length_4k,
                                ))
                            if (
                                self.profile_source is not None
                                and self.profile_source.observes_host_writes
                            ):
                                self.profile_source.observe(
                                    segment_id=routed.segment_id,
                                    timestamp_us=routed.timestamp_us,
                                    lba_4k=routed.lba_4k,
                                    length_4k=routed.length_4k,
                                )
                            if self.burst_tracker is not None:
                                self.burst_tracker.observe(
                                    segment_id=routed.segment_id,
                                    timestamp_us=routed.timestamp_us,
                                    length_4k=routed.length_4k,
                                )
                            temporal_load_tracker.observe(
                                ssd_id=target_ssd,
                                timestamp_us=routed.timestamp_us,
                                length_4k=routed.length_4k,
                            )
                            last_replayed_timestamp_us = routed.timestamp_us
                            request_records += 1
                            host_write_blocks += routed.length_4k
                    route_source_records_scanned = examined_request_records
                    next_trace_timestamp_us = cursor.next_timestamp_us
                else:
                    next_trace_timestamp_us = (
                        cursor.next_timestamp_us if cursor is not None else None
                    )
                # Initialize every never-used SSD once. Prefix planning/snapshot
                # boundaries also advance otherwise-idle SSDs so the immutable
                # generation has exact native Segment counts for every device.
                if not reuse_replay_prefix:
                    requires_prefix_live_state = (
                        self.replay_prefix_state_out is not None
                        and replay_prefix_end_us is not None
                        and warmup_end_us <= epoch_end_us <= replay_prefix_end_us
                    )
                    for device in self.devices:
                        if (
                            device.ssd_id not in event_paths
                            and (
                                requires_prefix_live_state
                                or not self.ssd_pool.checkpoint_path(
                                    device.ssd_id
                                ).exists()
                            )
                        ):
                            event_path = (
                                epoch_dir
                                / f"ssd-{device.ssd_id:04d}.host.events"
                            )
                            write_event_file(event_path, ())
                            event_paths[device.ssd_id] = event_path
                host_replay_wall_seconds = time.perf_counter() - host_replay_started
                host_event_write_bytes = sum(
                    path.stat().st_size
                    for path in event_paths.values()
                    if path.is_file()
                )

                host_ssd_started = time.perf_counter()
                if reuse_replay_prefix:
                    host_phase = self._reused_replay_prefix_host_phase(
                        epoch_index=epoch_index,
                        observed={
                            "epoch_index": epoch_index,
                            "start_timestamp_us": epoch_start_us,
                            "end_timestamp_us": epoch_end_us,
                            "examined_request_records": examined_request_records,
                            "request_records": request_records,
                            "dropped_out_of_capacity_request_records": (
                                dropped_capacity_records
                            ),
                            "dropped_out_of_capacity_host_write_blocks": (
                                dropped_capacity_blocks
                            ),
                            "host_write_blocks": host_write_blocks,
                            "arrived_volumes": arrived_volumes,
                            "admitted_segments": admitted_segments,
                        },
                    )
                    host_ssd_timing = {}
                    host_ssd_scheduler = {}
                else:
                    host_phase = (
                        self._advance_phase(
                            event_paths,
                            phase="host_replay", timestamp_us=epoch_end_us,
                            expected_totals={"host_write_blocks": host_write_blocks},
                            emit_live_pages=(
                                getattr(
                                    self.ssd_pool,
                                    "live_count_layout",
                                    None,
                                )
                                is None
                                and (
                                    self.migration_policy.name != "no_migration"
                                    or requires_prefix_live_state
                                )
                            ),
                            emit_live_counts=(
                                self.migration_policy.requires_live_page_costs
                                or requires_prefix_live_state
                            ),
                        )
                        if event_paths
                        else {}
                    )
                    host_ssd_timing = (
                        dict(self.ssd_pool.last_timing_by_ssd)
                        if event_paths
                        else {}
                    )
                    host_ssd_scheduler = (
                        dict(self.ssd_pool.last_scheduler_diagnostics)
                        if event_paths
                        else {}
                    )
                    host_ssd_scheduler["host_event_write_bytes"] = (
                        host_event_write_bytes
                    )
                host_ssd_wall_seconds = time.perf_counter() - host_ssd_started
                applied_host_writes = sum(
                    metrics.get("host_write_blocks", 0)
                    for metrics in host_phase.values()
                )
                if applied_host_writes != host_write_blocks:
                    raise RuntimeError(
                        "routed host writes differ from SSD-applied writes"
                    )
                self._remember_complete_state(epoch_end_us)
                if cold_start_assignments is None and epoch_end_us == warmup_end_us:
                    cold_start_assignments = dict(self.state.assignments)
                if (
                    replay_prefix_end_us is not None
                    and epoch_end_us == replay_prefix_end_us
                ):
                    if self.replay_prefix_state_out is not None:
                        self.ssd_pool.stage_snapshot(
                            self.replay_prefix_state_out
                        )
                    elif self.replay_prefix_state_in is not None:
                        self._report_progress(
                            "prefix_snapshot_restore_started",
                            epoch=epoch_index,
                        )
                        metadata = self.ssd_pool.restore_snapshot(
                            self.replay_prefix_state_in,
                            expected_identity=(
                                self.replay_prefix_state_identity or ""
                            ),
                        )
                        if (
                            metadata.get("snapshot_timestamp_us")
                            != replay_prefix_end_us
                        ):
                            raise ValueError(
                                "replay-prefix SSD snapshot boundary does not match replay"
                            )
                        self._report_progress(
                            "prefix_snapshot_restore_completed",
                            epoch=epoch_index,
                        )
                        if metadata.get("cold_mapping_sha256") != (
                            self._assignment_fingerprint(cold_start_assignments)
                        ):
                            raise ValueError(
                                "replay-prefix SSD snapshot cold mapping does not match replay"
                            )
                        if self.consume_replay_prefix_state:
                            shutil.rmtree(self.replay_prefix_state_in)

                profile_snapshot_started = time.perf_counter()
                snapshot = (
                    self.profile_source.snapshot(epoch_end_us)
                    if profile_decision_boundary
                    else ProfileSnapshot(
                        decision_timestamp_us=epoch_end_us,
                        horizon_seconds=self.profile_horizon_seconds,
                        profiles={},
                        evidence={},
                    )
                )
                known_segment_ids = set(self.state.segments)
                snapshot = ProfileSnapshot(
                    decision_timestamp_us=snapshot.decision_timestamp_us,
                    horizon_seconds=snapshot.horizon_seconds,
                    profiles={
                        segment_id: profile
                        for segment_id, profile in snapshot.profiles.items()
                        if segment_id in known_segment_ids
                    },
                    evidence={
                        segment_id: evidence
                        for segment_id, evidence in snapshot.evidence.items()
                        if segment_id in known_segment_ids
                    },
                    retention_batch=(
                        replace(snapshot.retention_batch,
                            observations={sid: obs for sid, obs in snapshot.retention_batch.observations.items()
                                          if sid in known_segment_ids},
                            partial_request_counts={sid: count for sid, count in snapshot.retention_batch.partial_request_counts.items()
                                                    if sid in known_segment_ids})
                        if snapshot.retention_batch is not None else None
                    ),
                    role_generation_request=snapshot.role_generation_request,
                    component_decision=snapshot.component_decision,
                )
                decision_live_pages = None
                if (
                    self.role_generator is not None
                    and snapshot.role_generation_request is not None
                ):
                    reused_decision_live_pages = (
                        reuse_replay_prefix
                        and replay_prefix_end_us is not None
                        and epoch_end_us < replay_prefix_end_us
                    )
                    if reused_decision_live_pages:
                        # Prefix consumers have reconstructed the control plane
                        # but do not own physical checkpoints until the prefix
                        # boundary is restored. Reuse the producer's exact
                        # per-epoch counts instead of inspecting an empty pool.
                        decision_live_pages = (
                            self._reused_replay_prefix_live_pages(epoch_index)
                        )
                    else:
                        decision_live_pages = (
                            count_native_live_pages_by_segment(
                                self.state,
                                live_counts_by_ssd=self.ssd_pool.live_counts(),
                                catalog=self.catalog,
                            )
                            if getattr(self.ssd_pool, "live_count_layout", None)
                            is not None
                            else count_live_pages_by_segment(
                                self.state,
                                live_extents_by_ssd=self.ssd_pool.live_extents(),
                                catalog=self.catalog,
                            )
                        )
                    request = snapshot.role_generation_request
                    snapshot = replace(
                        snapshot,
                        role_generation_request=replace(
                            request,
                            live_pages=np.asarray(
                                [
                                    decision_live_pages[segment_id]
                                    for segment_id in request.segment_ids
                                ],
                                dtype=np.int64,
                            ),
                            metadata={
                                **dict(request.metadata),
                                "live_pages_source": "checkpoint_exact",
                                "live_pages_reused_from_prefix": (
                                    reused_decision_live_pages
                                ),
                            },
                        ),
                    )
                self._update_role_catalog(
                    snapshot=snapshot,
                    known_segment_ids=known_segment_ids,
                )
                profile_snapshot_wall_seconds = (
                    time.perf_counter() - profile_snapshot_started
                )
                self.state = self.state.with_profiles(snapshot.profiles)
                burst_snapshot = (
                    self.burst_tracker.snapshot(epoch_end_us)
                    if self.burst_tracker is not None
                    else None
                )
                if (
                    self.replay_prefix_state_out is not None
                    and replay_prefix_end_us is not None
                    and warmup_end_us <= epoch_end_us < replay_prefix_end_us
                ):
                    planning_live_pages_by_epoch[str(epoch_index)] = (
                        count_native_live_pages_by_segment(
                            self.state,
                            live_counts_by_ssd=self.ssd_pool.live_counts(),
                            catalog=self.catalog,
                        )
                        if getattr(self.ssd_pool, "live_count_layout", None)
                        is not None
                        else count_live_pages_by_segment(
                            self.state,
                            live_extents_by_ssd=self.ssd_pool.live_extents(),
                            catalog=self.catalog,
                        )
                    )
                have_future_requests = (
                    next_trace_timestamp_us is not None
                    and (
                        self.end_timestamp_us is None
                        or next_trace_timestamp_us < self.end_timestamp_us
                    )
                )
                if is_warmup and epoch_end_us < warmup_end_us:
                    plan = MigrationPlan(
                        policy=self.migration_policy.name,
                        diagnostics={"skipped": "profiling_warmup"},
                    )
                    planning_live_extents = None
                    planning_timing = {"live_page_count": 0.0, "planner": 0.0}
                else:
                    cached_prefix_live_pages = (
                        self._reused_replay_prefix_live_pages(epoch_index)
                        if (
                            reuse_replay_prefix
                            and replay_prefix_end_us is not None
                            and epoch_end_us < replay_prefix_end_us
                            and self.migration_policy.requires_live_page_costs
                        )
                        else None
                    )
                    plan, planning_live_extents, planning_timing = self._plan_migration(
                        have_future_requests=have_future_requests,
                        snapshot=snapshot,
                        burst_snapshot=burst_snapshot,
                        epoch_index=epoch_index,
                        replay_prefix_live_pages=cached_prefix_live_pages,
                        decision_live_pages=decision_live_pages,
                        migration_allowed=(replay_prefix_end_us is None or epoch_end_us >= replay_prefix_end_us),
                    )
                    if (
                        reuse_replay_prefix
                        and replay_prefix_end_us is not None
                        and epoch_end_us < replay_prefix_end_us
                        and plan.moves
                    ):
                        raise RuntimeError(
                            "replay-prefix reuse is invalid because treatment "
                            "planned migration before the prefix boundary"
                        )
                try:
                    migration_output = self._execute_migration_round(
                        plan, epoch_dir, live_extents_by_ssd=planning_live_extents,
                        timestamp_us=epoch_end_us)
                    planning_timing['planner'] += self._continuation_planner_seconds
                except Exception as exc:
                    self._record_failure("migration", epoch_end_us, exc)
                    raise
                (
                    actual_migration, actual_invalidated, migration_phase,
                    migration_ssd_timing, migration_materialization_wall_seconds,
                    migration_ssd_wall_seconds, migration_ssd_scheduler,
                ) = migration_output
                plan = self._last_execution_plan or plan
                epoch_wall_seconds = time.perf_counter() - epoch_wall_started
                result = ClusterEpochResult(
                    epoch_index=epoch_index,
                    is_warmup=is_warmup,
                    start_timestamp_us=epoch_start_us,
                    end_timestamp_us=epoch_end_us,
                    ssd_ids=tuple(device.ssd_id for device in self.devices),
                    examined_request_records=examined_request_records,
                    request_records=request_records,
                    dropped_out_of_capacity_request_records=(
                        dropped_capacity_records
                    ),
                    dropped_out_of_capacity_host_write_blocks=(
                        dropped_capacity_blocks
                    ),
                    dropped_out_of_capacity_volume_ids=tuple(sorted(
                        dropped_capacity_volume_ids
                    )),
                    host_write_blocks=host_write_blocks,
                    arrived_volumes=arrived_volumes,
                    admitted_segments=admitted_segments,
                    eligible_profiled_segments=sum(item.eligible for item in snapshot.evidence.values()),
                    pending_profiled_segments=(
                        len(snapshot.retention_batch.partial_request_counts)
                        if snapshot.retention_batch is not None else sum(
                            int(item.pending_intervals > 0) for item in snapshot.evidence.values()
                        )
                    ),
                    profile_source=(
                        self.profile_source.name
                        if self.profile_source is not None
                        else "disabled"
                    ),
                    profile_window_end_timestamp_us=max(
                        (
                            item.window_end_timestamp_us
                            for item in snapshot.evidence.values()
                        ),
                        default=None,
                    ),
                    host_route_mode=(
                        host_route_mode
                    ),
                    host_route_source_records_scanned=(
                        route_source_records_scanned
                    ),
                    native_route_wall_seconds=native_route_wall_seconds,
                    ssd_replay_mode=(
                        "reused_prefix_snapshot"
                        if reuse_replay_prefix
                        else "simulated"
                    ),
                    host_replay_wall_seconds=host_replay_wall_seconds,
                    host_ssd_wall_seconds=host_ssd_wall_seconds,
                    profile_snapshot_wall_seconds=profile_snapshot_wall_seconds,
                    live_page_count_wall_seconds=planning_timing[
                        "live_page_count"
                    ],
                    migration_planner_wall_seconds=planning_timing["planner"],
                    migration_materialization_wall_seconds=(
                        migration_materialization_wall_seconds
                    ),
                    migration_plan=plan,
                    actual_migration_write_blocks=actual_migration,
                    actual_invalidated_pages=actual_invalidated,
                    migration_ssd_wall_seconds=migration_ssd_wall_seconds,
                    epoch_wall_seconds=epoch_wall_seconds,
                    host_phase_by_ssd=host_phase,
                    migration_phase_by_ssd=migration_phase,
                    host_ssd_timing_by_ssd=host_ssd_timing,
                    migration_ssd_timing_by_ssd=migration_ssd_timing,
                    host_ssd_scheduler=host_ssd_scheduler,
                    migration_ssd_scheduler=migration_ssd_scheduler,
                )
                self._remember_complete_state(epoch_end_us)
                epochs.append(result)
                if epoch_callback is not None:
                    epoch_callback(result)
                if (
                    self.replay_prefix_state_out is not None
                    and replay_prefix_end_us is not None
                    and epoch_end_us == replay_prefix_end_us
                ):
                    route_cache_metadata = None
                    if prefix_route_cache_staging is not None:
                        route_cache_target = (
                            self.replay_prefix_state_out / "native-route-prefix-cache"
                        )
                        prefix_route_cache_staging.replace(route_cache_target)
                        route_cache_metadata = {
                            "schema": "wasp-cluster-route-prefix-cache-v1",
                            "directory": route_cache_target.name,
                            "epoch_count": len(
                                tuple(route_cache_target.glob("epoch-*"))
                            ),
                        }
                    self.ssd_pool.complete_snapshot(
                        self.replay_prefix_state_out,
                        metadata={
                            "identity": self.replay_prefix_state_identity,
                            "snapshot_timestamp_us": replay_prefix_end_us,
                            "warmup_end_timestamp_us": warmup_end_us,
                            "cold_mapping_sha256": self._assignment_fingerprint(
                                cold_start_assignments or {}
                            ),
                            "prefix_epochs": [
                                self._replay_prefix_epoch_reference(epoch)
                                for epoch in epochs
                                if epoch.end_timestamp_us
                                <= replay_prefix_end_us
                            ],
                            "planning_live_pages_by_epoch": (
                                planning_live_pages_by_epoch
                            ),
                            "native_route_prefix_cache": route_cache_metadata,
                        },
                    )

            epoch_index += 1
            epoch_start_us = epoch_end_us
            if epoch_end_us == self.stop_after_migration_timestamp_us:
                self._report_progress(
                    "migration_only_terminal_reached",
                    epoch=epoch_index - 1,
                    timestamp_us=epoch_end_us,
                )
                break

        temporal_load_tracker.finish(
            epochs[-1].end_timestamp_us
            if self.stop_after_migration_timestamp_us is not None and epochs
            else self.end_timestamp_us
            if self.end_timestamp_us is not None
            else (last_replayed_timestamp_us or self.start_timestamp_us) + 1
        )

        return OnlineClusterRunResult(
            admission_policy=self.admission_policy.name,
            migration_policy=self.migration_policy.name,
            profile_source=(
                self.profile_source.name
                if self.profile_source is not None
                else "disabled"
            ),
            profile_source_diagnostics=(
                self.profile_source.diagnostics()
                if self.profile_source is not None
                else {
                    "profile_source": "disabled",
                    "reason": "migration_policy_does_not_require_profiles",
                }
            ),
            burst_diagnostics=(
                self.burst_tracker.diagnostics()
                if self.burst_tracker is not None
                else {
                    "burst_source": "disabled",
                    "reason": "migration_policy_does_not_require_burst_history",
                }
            ),
            temporal_load_diagnostics=temporal_load_tracker.diagnostics(),
            epochs=tuple(epochs),
            cold_start_assignments=(cold_start_assignments or {}),
            final_state=self.state,
        )


__all__ = [
    "ClusterEpochResult",
    "OnlineClusterRunResult",
    "OnlineClusterSimulator",
]
