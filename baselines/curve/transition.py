"""baselines.curve.transition: paper comparison implementation."""
from __future__ import annotations
from baselines.curve.model import AffinityPlan
from typing import Callable
from baselines.capacity import CapacityLedger
from baselines.curve.write_load import CausalHostWriteWindow
from weave.cluster.state import ClusterState
from collections import Counter
from baselines.curve.catalog import CurveReferenceState
from baselines.curve.source_order import DirectionalSourceOrder
from typing import Mapping
from weave.cluster.model import MigrationMove
from baselines.curve.opportunity import MigrationOpportunityScorer
from weave.cluster.model import MigrationPlan
from baselines.curve.placement import PlacementConstraints
from baselines.curve.write_load import WriteLoadGuardConfig
from weave.cluster.migration import build_migration_batches
from dataclasses import dataclass
from dataclasses import field
import time


TRANSITION_ALGORITHM = "dual_resource_bound_first_v1"


_REASONS = ("capacity", "write", "gc")


_CAPACITY_BLOCKS = {
    "migration_peak_overflow", "batch_copy_peak_overflow",
    "planned_live_capacity_blocked", "live_capacity_band_blocked", "elastic_quota_blocked",
}


@dataclass
class _Search:
    started: float
    last_progress: float
    pass_index: int = 0
    counters: Counter = field(default_factory=Counter)
    seconds: Counter = field(default_factory=Counter)
    deferred: dict[str, dict] = field(default_factory=dict)


@dataclass(frozen=True)
class IncrementalAffinityTransitionPlanner:
    """Inspect each candidate once per pass; never restart after an acceptance."""

    max_candidate_passes: int = 2
    max_execution_batches: int = 2
    progress_callback: Callable[[Mapping[str, object]], None] | None = field(
        default=None, compare=False, repr=False,
    )
    progress_interval_seconds: float = 60.0
    name: str = "curve_bounded_direct_transition"

    def __post_init__(self) -> None:
        for value in (self.max_candidate_passes, self.max_execution_batches):
            if type(value) is not int or value <= 0:
                raise ValueError("transition pass and execution batch limits must be positive integers")
        if self.progress_interval_seconds <= 0:
            raise ValueError("transition progress interval must be positive")

    def plan(
        self, *, state: ClusterState, curve_state: CurveReferenceState,
        affinity_plan: AffinityPlan, live_pages_by_segment: Mapping[str, int],
        write_window: CausalHostWriteWindow, write_load_config: WriteLoadGuardConfig,
        profile_evidence: Mapping[str, "SegmentProfileEvidence"] | None = None,
        capacity_ledger: CapacityLedger | None = None,
        protected_residence_by_segment: Mapping[str, int] | None = None,
        candidate_segment_ids: frozenset[str] | None = None,
        evidence_stage: str = "bound",
        execution_batch_offset: int = 0,
    ) -> MigrationPlan:
        started = time.perf_counter()
        search = _Search(started, started)
        self._report_progress(search, force=True)
        constraints = PlacementConstraints(
            state=state, groups=affinity_plan.groups,
            effective_affinity_by_group=affinity_plan.effective_affinity_by_group,
            selected_home_pools_by_group=affinity_plan.selected_home_pools_by_group,
            home_class_by_ssd=curve_state.home_class_by_ssd,
            home_pool_by_ssd=curve_state.home_pool_by_ssd,
            elastic_capacity_by_home_pool=affinity_plan.elastic_capacity_by_home_pool,
            live_pages_by_segment=live_pages_by_segment,
            write_window=write_window, write_load_config=write_load_config,
            capacity_ledger=capacity_ledger,
            protected_residence_by_segment=protected_residence_by_segment,
        )
        if evidence_stage not in {"bound", "tentative"}:
            raise ValueError("unknown Curve-cluster evidence stage")
        authorized = constraints.bound_members if evidence_stage == "bound" else (
            set(constraints.group_by_segment) - constraints.bound_members
        )
        candidate_ids = frozenset(authorized if candidate_segment_ids is None else authorized & set(candidate_segment_ids))
        constraints.movable.intersection_update(candidate_ids)
        home_version = curve_state.structure_fingerprint
        tracker = constraints.tracker(state.assignments)
        write = constraints.historical_write
        reference = write.freeze_reference()
        write.begin_write_repair()
        scorer = MigrationOpportunityScorer(
            state=state, curve_state=curve_state, profile_evidence=profile_evidence or {},
            current_write_blocks=write.segment_totals,
        )
        initial = tracker.summary
        mapping_before = dict(sorted(state.assignments.items()))
        stages = [write.stage_payload("round_start" if evidence_stage == "bound" else "tentative_start_after_bound_commit")]
        moves = []
        batches = []
        reason_counts = Counter()
        expansion_candidates = Counter()
        pass_rows = []
        tentative = evidence_stage == "tentative"
        for pass_index in range(self.max_candidate_passes):
            if len(batches) >= self.max_execution_batches:
                break
            search.pass_index = pass_index
            search.counters["candidate_passes"] += 1
            queue_started = time.perf_counter()
            queue = DirectionalSourceOrder(
                candidate_ids & constraints.movable, tracker=tracker, scorer=scorer,
                live=live_pages_by_segment, tentative=tentative,
            )
            search.seconds["source_order"] += time.perf_counter() - queue_started
            # These are possible independent migrations, not credited free space.
            outgoing_sources = {tracker.assignment[sid] for sid in candidate_ids & constraints.movable}
            target_order = constraints.ssd_ids
            batch_before = {
                ssd: int(tracker.loads[ssd].wss_blocks) for ssd in constraints.ssd_ids
            }
            incoming = dict.fromkeys(constraints.ssd_ids, 0)
            batch_moves = []
            while (candidate := queue.pop()) is not None:
                sid, phase, tier = candidate
                search.counters["source_segments_scanned"] += 1
                if not tracker.is_active(sid, phase=phase):
                    continue
                if tentative and (
                    tracker.assignment[sid] in constraints.allowed_ssds(sid)
                    or constraints.home_class_by_ssd[tracker.assignment[sid]]
                    == constraints.group_by_segment[sid].placement_class_id
                ):
                    continue
                normal = tuple(ssd for ssd in target_order if ssd in constraints.allowed_ssds(sid))
                action, blocked = self._find_move(
                    sid, normal, phase, None, tracker, constraints, scorer,
                    live_pages_by_segment, batch_before, incoming, search,
                )
                can_retry = (
                    pass_index + 1 < self.max_candidate_passes
                    and len(batches) + 1 < self.max_execution_batches
                )
                wait_for_target = bool((set(normal) - {tracker.assignment[sid]}) & outgoing_sources) and can_retry
                expansion_reason = (
                    "capacity_blocked" if phase == "capacity" or blocked & _CAPACITY_BLOCKS
                    else "write_load_blocked" if phase == "write" or "historical_write_band_blocked" in blocked
                    else "co_location_blocked" if "co_location_limit_blocked" in blocked
                    else None
                )
                if action is None and expansion_reason and not wait_for_target and not tentative:
                    group = constraints.group_by_segment[sid]
                    compatible = curve_state.profile_groups[
                        group.profile_group_id
                    ].compatible_placement_class_order
                    rank = {cid: i for i, cid in enumerate(compatible)}
                    target_rank = {ssd: i for i, ssd in enumerate(target_order)}
                    foreign = tuple(sorted(
                        (ssd for ssd in target_order if ssd not in constraints.allowed_ssds(sid)),
                        key=lambda ssd: (
                            rank.get(constraints.home_class_by_ssd[ssd], len(rank)),
                            target_rank[ssd],
                        ),
                    ))
                    expansion_candidates[(group.group_id, expansion_reason)] += len(foreign)
                    action, foreign_blocked = self._find_move(
                        sid, foreign, phase, expansion_reason, tracker, constraints, scorer,
                        live_pages_by_segment, batch_before, incoming, search,
                    )
                    blocked |= foreign_blocked
                if action is None:
                    search.deferred[sid] = {
                        "pass": pass_index + 1, "reason": phase,
                        "blocked_reasons": sorted(blocked),
                        "waiting_for_target_outgoing": bool(wait_for_target and expansion_reason),
                        "candidate_target_ssds": list(normal),
                    }
                    continue
                move = self._move(
                    action, tracker, constraints, scorer, curve_state,
                    live_pages_by_segment, batch_index=execution_batch_offset + len(batches), pass_index=pass_index,
                    home_version=home_version,
                )
                move.diagnostics.update({
                    "evidence_stage": evidence_stage,
                    "candidate_tier": "affinity" if tier == 0 else "bound_domain_balance",
                    "source_pressure_before": list(tracker.resource_pressure(action.source_ssd)),
                    "target_pressure_before": list(tracker.resource_pressure(action.target_ssd)),
                    "primary_direction": action.primary_direction,
                    "joint_resource_score_before": action.joint_score_before,
                    "joint_resource_score_after": action.joint_score_after,
                    "co_location_limit": constraints.group_by_segment[sid].co_location_limit,
                    "target_group_count_before": tracker.group_counts[
                        (constraints.group_by_segment[sid].group_id, action.target_ssd)],
                })
                tracker.apply_move(action)
                constraints.movable.remove(sid)
                incoming[action.target_ssd] += live_pages_by_segment[sid]
                moves.append(move)
                batch_moves.append(sid)
                reason_counts[phase] += 1
                search.counters["accepted_actions"] += 1
                search.deferred.pop(sid, None)
                self._report_progress(search)
            if batch_moves:
                batches.append(tuple(batch_moves))
                stages.append(write.stage_payload(f"after_execution_batch_{execution_batch_offset + len(batches)}_planned"))
            pass_rows.append({
                "pass": pass_index + 1, "source_candidates": len(queue.checked),
                "accepted_actions": len(batch_moves), "batch_index": execution_batch_offset + len(batches) - 1 if batch_moves else None,
                "copy_peak_pages": {str(ssd): batch_before[ssd] + incoming[ssd] for ssd in incoming},
            })
            self._report_progress(search, force=True)
            if not queue.checked:
                break
        final = write.validate_exact()
        tracker.validate_exact()
        stages.append(write.stage_payload(f"{evidence_stage}_final"))
        unresolved = {phase: tracker.active_segments(phase=phase) for phase in _REASONS}
        counts = {phase: len(ids) for phase, ids in unresolved.items()}
        samples = {phase: list(ids[:64]) for phase, ids in unresolved.items()}
        unresolved_ssds = {phase: list(tracker.unresolved_ssds(phase=phase)) for phase in _REASONS}
        search.deferred = {
            sid: row for sid, row in search.deferred.items() if self._reason(sid, tracker) is not None
        }
        for phase, ids in unresolved.items():
            for sid in ids:
                search.deferred.setdefault(sid, {
                    "reason": phase,
                    "blocked_reasons": ["not_checked_after_latest_changes"],
                })
        residual = tracker.summary
        has_residual = any(unresolved_ssds.values())
        status = (
            "no_actionable_bound_segments" if not affinity_plan.groups
            else "partial_improvement" if moves and has_residual
            else "improved" if moves
            else "no_safe_improvement" if has_residual else "no_action_required"
        )
        control = {
            "max_candidate_passes": self.max_candidate_passes,
            "max_execution_batches": self.max_execution_batches,
            "passes": pass_rows,
            "deferred_candidates": dict(sorted(search.deferred.items())),
            "execution_batches": [list(batch) for batch in batches],
            "evidence_stage": evidence_stage,
            "priority": ["bound_affinity", "bound_domain_balance", "tentative_after_bound_commit"],
            "write_reference_timing": "round_start",
            "candidate_pass_limit_reached": len(pass_rows) == self.max_candidate_passes,
            "execution_batch_limit_reached": len(batches) == self.max_execution_batches,
        }
        migration_pages = sum(move.estimated_live_pages for move in moves)
        relief = max(0, initial.capacity_pressure_pages - residual.capacity_pressure_pages)
        plan = MigrationPlan(
            policy=self.name, moves=tuple(moves), execution_batches=tuple(batches),
            diagnostics={
                "status": status, "algorithm": TRANSITION_ALGORITHM,
                "initial": initial.to_dict(), "residual": residual.to_dict(),
                "action_counts_by_reason": dict(reason_counts),
                "direct_moves": len(moves), "action_count": len(moves),
                "unresolved_segment_counts": counts, "unresolved_segment_samples": samples,
                "unresolved_ssds_by_phase": unresolved_ssds,
                "residual_reason_counts": {"write": tracker.write_residual_reasons()},
                "migration_live_pages": migration_pages, "moved_segments": len(moves),
                "capacity_pressure_relief_pages": relief,
                "capacity_pressure_relief_per_migration_page": relief / migration_pages if migration_pages else 0.0,
                "minimum_capacity_residual_pages": capacity_ledger.minimum_residual_pressure_pages if capacity_ledger else 0,
                "write_load_guard": write_load_config.to_dict(),
                "write_load_reference": reference.to_dict(), "write_load_final": final.to_dict(),
                "write_load_accounting": write.performance_diagnostics(),
                "write_load_source_fingerprint": write.source_fingerprint,
                "expansion_candidates": {str(k): v for k, v in expansion_candidates.items()},
                "expansion_used": constraints.expansions_by_group,
                "blocked_reason_counts": dict(sorted(constraints.blocked_reason_counts.items())),
                "bounded_direct_planning": control,
                "search": {**dict(search.counters), **{key + "_seconds": value for key, value in search.seconds.items()}},
                "planning_seconds": time.perf_counter() - started,
                "opportunity_score_semantics": "recent_writes_times_positive_class_distance_gain_per_live_page",
                "moved_opportunity_score_sum": sum(move.diagnostics["opportunity"]["opportunity_score"] for move in moves),
            },
        )
        if capacity_ledger is not None:
            build_migration_batches(
                state, plan, live_pages_by_segment=live_pages_by_segment,
                execution_limits_by_ssd={ssd: limit.execution_pages for ssd, limit in capacity_ledger.limits.items()},
                planned_limits_by_ssd={ssd: limit.planned_pages for ssd, limit in capacity_ledger.limits.items()},
                enforce_nominal_capacity=False,
            )
        plan.diagnostics["planning_seconds"] = time.perf_counter() - started
        return plan

    @staticmethod
    def _reason(sid, tracker):
        phase = tracker.primary_direction(tracker.assignment[sid]) or "gc"
        return phase if tracker.is_active(sid, phase=phase) else None

    def _find_move(
        self, sid, targets, phase, expansion_reason, tracker, constraints, scorer,
        live, batch_before, incoming, search,
    ):
        started = time.perf_counter()
        blocked = set()
        source = tracker.assignment[sid]
        best = None
        best_key = None
        for target in targets:
            if target == source:
                continue
            search.counters["direct_candidate_evaluations"] += 1
            ledger = constraints.capacity_ledger
            limit = ledger.limits[target].execution_pages if ledger else constraints.state.device(target).physical_capacity_blocks
            if limit is not None and batch_before[target] + incoming[target] + live[sid] > limit:
                constraints.blocked_reason_counts["batch_copy_peak_overflow"] += 1
                blocked.add("batch_copy_peak_overflow")
                continue
            before = Counter(constraints.blocked_reason_counts)
            action = tracker.evaluate_move(
                sid, target, phase=phase, allow_affinity_expansion=expansion_reason is not None,
                expansion_reason=expansion_reason,
            )
            blocked.update(key for key, count in constraints.blocked_reason_counts.items() if count > before[key])
            self._report_progress(search)
            if action is None:
                continue
            opportunity = scorer.estimate(sid, source, target, live[sid])
            group = constraints.group_by_segment[sid]
            organization_gain = (
                source not in constraints.allowed_ssds(sid)
                and opportunity.opportunity_score > 0
            ) or tracker.group_counts[(group.group_id, source)] > group.co_location_limit or (
                tracker.group_spread(group.group_id) < group.achievable_spread_ssds
                and tracker.group_counts[(group.group_id, source)] > 1
                and tracker.group_counts[(group.group_id, target)] == 0)
            improves = phase != "gc" or organization_gain
            if improves:
                key = ((opportunity.target_lifecycle_distance if expansion_reason else 0),
                       action.joint_score_after, target)
                if best_key is None or key < best_key:
                    best, best_key = action, key
            else:
                blocked.add("no_organization_improvement")
        search.seconds["direct_search"] += time.perf_counter() - started
        return best, blocked

    @staticmethod
    def _move(action, tracker, constraints, scorer, curve_state, live, *, batch_index, pass_index, home_version):
        sid, source, target = action.segment_id, action.source_ssd, action.target_ssd
        group = constraints.group_by_segment[sid]
        expansion = next((reason for member, dest, reason in action.affinity_expansions if member == sid and dest == target), None)
        write = constraints.historical_write
        return MigrationMove(
            segment_id=sid, source_ssd_id=source, target_ssd_id=target,
            estimated_live_pages=live[sid],
            reason={"capacity": "curve_capacity_safety", "write": "curve_write_load_repair", "gc": "curve_affinity_adjustment"}[action.phase],
            diagnostics={
                "phase": action.phase, "action_kind": "direct",
                "planned_execution_batch": batch_index, "candidate_pass": pass_index + 1,
                "opportunity": scorer.estimate(sid, source, target, live[sid]).to_dict(),
                "historical_host_write_blocks": write.segment_totals[sid],
                "capacity_required": action.capacity_required,
                "write_balance_blocked_ssds": list(action.write_load.blocked_ssds),
                "affinity_expansion": expansion is not None, "expansion_reason": expansion or "none",
                "target_home_pool_id": constraints.home_pool_by_ssd[target],
                "home_configuration_version": home_version,
                "foreign_residence_required": constraints.home_class_by_ssd[target] != group.placement_class_id,
                "write_load_before": {"source": write.device_load(source).to_dict(), "target": write.device_load(target).to_dict()},
                "write_load_after": {
                    "source": action.write_load.affected_devices[source].to_dict(),
                    "target": action.write_load.affected_devices[target].to_dict(),
                    "max_to_mean": action.write_load.max_to_mean,
                    "mean_device_ratio_variance": action.write_load.mean_device_ratio_variance,
                },
            },
        )

    def _report_progress(self, search, *, force=False):
        if self.progress_callback is None:
            return
        now = time.perf_counter()
        if not force and now - search.last_progress < self.progress_interval_seconds:
            return
        search.last_progress = now
        self.progress_callback({
            "phase": "bounded_direct_planning", "pass": search.pass_index + 1,
            "max_candidate_passes": self.max_candidate_passes,
            "max_execution_batches": self.max_execution_batches,
            "elapsed_seconds": now - search.started,
            **dict(search.counters),
        })
