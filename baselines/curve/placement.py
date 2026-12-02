"""baselines.curve.placement: paper comparison implementation."""
from __future__ import annotations
from baselines.capacity import CapacityLedger
from baselines.curve.write_load import CausalHostWriteWindow
from weave.cluster.state import ClusterState
from collections import Counter
from baselines.curve.write_load import HistoricalWriteLoadTracker
from typing import Mapping
from weave.placement.problem import ResourceVector
from typing import Sequence
from baselines.curve.model import VolumeProfileGroup
from baselines.curve.write_load import WriteLoadEvaluation
from baselines.curve.write_load import WriteLoadGuardConfig
from dataclasses import dataclass
import math
from baselines.curve.write_load import preserved_resource_band
from dataclasses import replace


@dataclass(frozen=True)
class PlacementSummary:
    affinity_debt: int
    co_location_excess: int
    elastic_excess: int
    capacity_pressure_pages: float
    write_overloaded_ssds: int
    write_excess: float
    historical_max_to_mean: float
    historical_mean_ratio_variance: float
    joint_resource_score: float

    def to_dict(self) -> dict[str, int | float]:
        return dict(vars(self))


@dataclass(frozen=True)
class MoveEvaluation:
    segment_id: str
    source_ssd: int
    target_ssd: int
    phase: str
    summary: PlacementSummary
    write_load: WriteLoadEvaluation
    joint_score_before: float
    joint_score_after: float
    primary_direction: str | None
    capacity_required: bool = False
    affinity_expansions: tuple[tuple[str, int, str], ...] = ()


@dataclass(frozen=True)
class _ChangeEvaluation:
    summary: PlacementSummary
    write_load: WriteLoadEvaluation
    capacity_required: bool
    affinity_expansions: tuple[tuple[str, int, str], ...]


class PlacementConstraints:
    """Account for all residents; the scheduler supplies evidence-qualified members."""

    def __init__(
        self,
        *,
        state: ClusterState,
        groups: Sequence[VolumeProfileGroup],
        effective_affinity_by_group: Mapping[str, tuple[int, ...]],
        selected_home_pools_by_group: Mapping[str, tuple[str, ...]],
        home_class_by_ssd: Mapping[int, str],
        home_pool_by_ssd: Mapping[int, str],
        elastic_capacity_by_home_pool: Mapping[str, int],
        live_pages_by_segment: Mapping[str, int],
        write_window: CausalHostWriteWindow,
        write_load_config: WriteLoadGuardConfig,
        capacity_ledger: CapacityLedger | None = None,
        protected_residence_by_segment: Mapping[str, int] | None = None,
    ) -> None:
        self.state = state
        self.balance_config = write_load_config
        self.capacity_ledger = capacity_ledger
        self.protected_residence = dict(protected_residence_by_segment or {})
        self.groups = tuple(groups)
        self.group_by_id = {group.group_id: group for group in self.groups}
        self.group_by_segment = {
            sid: group for group in self.groups for sid in group.segment_ids
        }
        self.bound_members = {sid for group in self.groups for sid in group.bound_segment_ids}
        self.movable = set(self.group_by_segment)
        if len(self.group_by_segment) != sum(len(group.segment_ids) for group in groups):
            raise ValueError("a Segment cannot belong to multiple placement groups")
        if self.movable - set(state.assignments):
            raise ValueError("placement groups contain an unmapped Segment")
        self.effective_affinity_by_group = {
            key: tuple(value) for key, value in effective_affinity_by_group.items()
        }
        self.selected_home_pools_by_group = {
            key: tuple(value) for key, value in selected_home_pools_by_group.items()
        }
        self.home_class_by_ssd = dict(home_class_by_ssd)
        self.home_pool_by_ssd = dict(home_pool_by_ssd)
        self.elastic_capacity_by_home_pool = dict(elastic_capacity_by_home_pool)
        self.expansions_by_group: dict[str, list[dict[str, object]]] = {}
        self.blocked_reason_counts: Counter[str] = Counter()
        self.ssd_ids = tuple(sorted(state.ssd_ids))
        if set(self.home_class_by_ssd) != set(self.ssd_ids):
            raise ValueError("Class Homes must cover every SSD exactly once")
        if set(self.home_pool_by_ssd) != set(self.ssd_ids):
            raise ValueError("Home Pools must cover every SSD exactly once")
        if set(self.effective_affinity_by_group) != set(self.group_by_id):
            raise ValueError("effective affinities must exactly cover active groups")
        if set(self.selected_home_pools_by_group) != set(self.group_by_id):
            raise ValueError("selected Home Pools must exactly cover active groups")
        if set(self.elastic_capacity_by_home_pool) != set(
            self.home_pool_by_ssd.values()
        ):
            raise ValueError(
                "elastic capacities must exactly cover the active Home Pools"
            )
        if set(live_pages_by_segment) != set(state.assignments):
            raise ValueError(
                "checkpoint live-page accounting must exactly cover the cluster mapping"
            )
        if any(
            type(value) is not int or value < 0
            for value in live_pages_by_segment.values()
        ):
            raise ValueError(
                "checkpoint live-page counts must be non-negative integers"
            )
        self.live_pages_by_segment = dict(live_pages_by_segment)
        self.historical_write = HistoricalWriteLoadTracker(
            snapshot=write_window,
            assignment=state.assignments,
            ssd_ids=self.ssd_ids,
            config=write_load_config,
        )
        self.resources = {
            sid: ResourceVector(
                allocated_capacity_blocks=float(
                    state.segments[sid].allocated_capacity_blocks
                ),
                wss_blocks=float(live_pages_by_segment[sid]),
                write_blocks=float(self.historical_write.segment_totals[sid]),
            )
            for sid in state.assignments
        }

    def allowed_ssds(self, segment_id: str) -> tuple[int, ...]:
        allowed = self.effective_affinity_by_group[
            self.group_by_segment[segment_id].group_id
        ]
        residence = self.protected_residence.get(segment_id)
        return (
            allowed + (residence,)
            if residence is not None and residence not in allowed
            else allowed
        )

    def register_expansion(
        self,
        *,
        segment_id: str,
        target_ssd: int,
        reason: str,
    ) -> None:
        group_id = self.group_by_segment[segment_id].group_id
        current = self.effective_affinity_by_group[group_id]
        if target_ssd not in current:
            self.effective_affinity_by_group[group_id] = current + (target_ssd,)
        pool_id = self.home_pool_by_ssd[target_ssd]
        pools = self.selected_home_pools_by_group[group_id]
        if pool_id not in pools:
            self.selected_home_pools_by_group[group_id] = pools + (pool_id,)
        rows = self.expansions_by_group.setdefault(group_id, [])
        if not any(row["ssd_id"] == target_ssd for row in rows):
            rows.append({
                "ssd_id": target_ssd,
                "home_pool_id": pool_id,
                "reason": reason,
                "used": True,
            })

    def tracker(self, assignment: Mapping[str, int]) -> "PlacementTracker":
        return PlacementTracker(self, assignment)


class PlacementTracker:
    """Evaluate direct moves against exact, incrementally maintained guards."""

    def __init__(
        self,
        constraints: PlacementConstraints,
        assignment: Mapping[str, int],
    ) -> None:
        self.constraints = constraints
        self.assignment = dict(assignment)
        if set(self.assignment) != set(constraints.state.assignments):
            raise ValueError("placement assignment must cover every admitted Segment")
        self.loads = {ssd: ResourceVector() for ssd in constraints.ssd_ids}
        self.segments_by_ssd = {ssd: set() for ssd in constraints.ssd_ids}
        for sid, ssd in self.assignment.items():
            self.segments_by_ssd[ssd].add(sid)
            self.loads[ssd] = self.loads[ssd] + constraints.resources[sid]
        self.total_live_pages = sum(constraints.live_pages_by_segment.values())
        self.mean_live_pages = self.total_live_pages / len(constraints.ssd_ids)
        self.mean_write_blocks = (
            constraints.historical_write.total_write_blocks / len(constraints.ssd_ids)
        )
        self._initial_live = {ssd: int(load.wss_blocks) for ssd, load in self.loads.items()}
        self._live_sumsq = sum(value * value for value in self._initial_live.values())
        self._capacity_high = {
            ssd: min(
                self.mean_live_pages * (1.0 + constraints.balance_config.capacity_tolerance),
                constraints.capacity_ledger.limits[ssd].planned_pages
                if constraints.capacity_ledger is not None else math.inf,
            ) for ssd in constraints.ssd_ids
        }
        self.group_counts = Counter(
            (group.group_id, self.assignment[sid])
            for sid, group in constraints.group_by_segment.items()
        )
        self.elastic_usage = dict.fromkeys(
            constraints.elastic_capacity_by_home_pool, 0
        )
        for sid, group in constraints.group_by_segment.items():
            ssd = self.assignment[sid]
            if constraints.home_class_by_ssd[ssd] != group.placement_class_id:
                self.elastic_usage[constraints.home_pool_by_ssd[ssd]] += 1
        self.affinity_debt_counts = Counter(
            (constraints.group_by_segment[sid].group_id, self.assignment[sid])
            for sid in constraints.bound_members
            if self.assignment[sid] not in constraints.allowed_ssds(sid)
        )
        self.summary = self._build_summary()

    def _q_excess(self, counts: Mapping[tuple[str, int], int]) -> int:
        return sum(
            max(
                0,
                count
                - self.constraints.group_by_id[group].co_location_limit,
            )
            for (group, _ssd), count in counts.items()
        )

    def _elastic_excess(self, usage: Mapping[str, int]) -> int:
        return sum(
            max(
                0,
                count - self.constraints.elastic_capacity_by_home_pool[pool],
            )
            for pool, count in usage.items()
        )

    def _write_excess(self) -> float:
        return self.constraints.historical_write.total_high_excess()

    def _build_summary(self) -> PlacementSummary:
        constraints = self.constraints
        write = constraints.historical_write.metrics()
        return PlacementSummary(
            affinity_debt=sum(
                self.assignment[sid] not in constraints.allowed_ssds(sid)
                for sid in constraints.bound_members
            ),
            co_location_excess=self._q_excess(self.group_counts),
            elastic_excess=self._elastic_excess(self.elastic_usage),
            capacity_pressure_pages=(
                sum(self.required_relief(ssd, "capacity") for ssd in constraints.ssd_ids)
            ),
            write_overloaded_ssds=sum(
                constraints.historical_write.device_over_high(ssd)
                for ssd in constraints.ssd_ids
            ),
            write_excess=self._write_excess(),
            historical_max_to_mean=write.max_to_mean,
            historical_mean_ratio_variance=write.mean_device_ratio_variance,
            joint_resource_score=self._joint_score(
                sum(int(load.wss_blocks) ** 2 for load in self.loads.values()),
                write.mean_device_ratio_variance,
            ),
        )

    def resource_ratios(self, ssd: int) -> tuple[float, float]:
        return (
            self.loads[ssd].wss_blocks / self.mean_live_pages if self.mean_live_pages else 0.0,
            self.constraints.historical_write.device_load(ssd).total_ratio,
        )

    def resource_pressure(self, ssd: int) -> tuple[float, float]:
        config = self.constraints.balance_config
        capacity, write = self.resource_ratios(ssd)
        return (max(0.0, capacity - 1.0) / config.capacity_tolerance,
                max(0.0, write - 1.0) / config.write_tolerance)

    def source_priority(self, ssd: int) -> tuple[float, float, int]:
        capacity, write = self.resource_pressure(ssd)
        return max(capacity, write), capacity + write, -ssd

    def required_relief(self, ssd: int, direction: str) -> float:
        if direction == "capacity":
            return max(0.0, self.loads[ssd].wss_blocks - self._capacity_high[ssd])
        if direction == "write":
            return max(0.0, self.constraints.historical_write.device_load(ssd).total_write_blocks
                       - self.mean_write_blocks * (1.0 + self.constraints.balance_config.write_tolerance))
        raise ValueError(f"unknown resource direction: {direction}")

    def primary_direction(self, ssd: int) -> str | None:
        config = self.constraints.balance_config
        capacity, write = self.resource_pressure(ssd)
        capacity_over = self.required_relief(ssd, "capacity") > (
            config.numerical_tolerance * max(1.0, self.mean_live_pages)
        )
        write_over = self.required_relief(ssd, "write") > (
            config.numerical_tolerance * max(1.0, self.mean_write_blocks)
        )
        if capacity_over and (not write_over or capacity >= write):
            return "capacity"
        return "write" if write_over else None

    def pressure_excess(self, ssd: int) -> float:
        return self.required_relief(ssd, "capacity")

    def _joint_score(self, live_sumsq: int, write_variance: float) -> float:
        config = self.constraints.balance_config
        count = len(self.constraints.ssd_ids)
        capacity_variance = (max(0.0, live_sumsq * count / self.total_live_pages ** 2 - 1.0)
                             if self.total_live_pages else 0.0)
        return count * (
            config.capacity_weight * capacity_variance / config.capacity_tolerance ** 2
            + config.write_weight * write_variance / config.write_tolerance ** 2
        )

    def joint_score(self) -> float:
        return self.summary.joint_resource_score

    def group_spread(self, group_id):
        return sum(self.group_counts[(group_id, d)] > 0 for d in self.constraints.ssd_ids)

    def is_active(self, segment_id: str, *, phase: str) -> bool:
        if segment_id not in self.constraints.movable:
            return False
        ssd = self.assignment[segment_id]
        if phase == "capacity":
            return self.required_relief(ssd, "capacity") > 0.0
        if phase == "write":
            return (
                self.constraints.historical_write.device_over_high(ssd)
            )
        if phase == "gc":
            if segment_id not in self.constraints.bound_members:
                return False
            group = self.constraints.group_by_segment[segment_id]
            return (ssd not in self.constraints.allowed_ssds(segment_id)
                    or self.group_counts[(group.group_id, ssd)] > group.co_location_limit
                    or (self.group_spread(group.group_id) < group.achievable_spread_ssds
                        and self.group_counts[(group.group_id, ssd)] > 1))
        raise ValueError(f"unknown Curve-cluster transition phase: {phase}")

    def active_segments(self, *, phase: str) -> tuple[str, ...]:
        return tuple(sorted(
            sid
            for sid in self.constraints.movable
            if self.is_active(sid, phase=phase)
        ))

    def unresolved_ssds(self, *, phase: str) -> tuple[int, ...]:
        """Goal residuals are independent of whether another object can move."""
        constraints = self.constraints
        if phase == "capacity":
            return tuple(ssd for ssd in constraints.ssd_ids if self.pressure_excess(ssd) > 0.0)
        if phase == "write":
            return tuple(sorted(
                ssd for ssd in constraints.ssd_ids
                if constraints.historical_write.device_over_high(ssd)
            ))
        if phase == "gc":
            return tuple(sorted({
                self.assignment[sid] for sid in constraints.group_by_segment
                if self.is_active(sid, phase="gc")
            }))
        raise ValueError(f"unknown Curve-cluster transition phase: {phase}")

    def write_residual_reasons(self) -> dict[str, int]:
        reasons: Counter[str] = Counter()
        write = self.constraints.historical_write
        for ssd in self.unresolved_ssds(phase="write"):
            movable_writes = [
                write.segment_totals[sid] for sid in self.segments_by_ssd[ssd]
                if sid in self.constraints.movable and write.segment_totals[sid] > 0
            ]
            if not movable_writes:
                reasons["no_movable_write_contribution"] += 1
            elif all(
                value * len(write.ssd_ids) > write.total_write_blocks * (1.0 + write.config.write_tolerance)
                for value in movable_writes
            ):
                reasons["indivisible_segment_write_pressure"] += 1
            else:
                reasons["bounded_candidates_or_receiving_constraints"] += 1
        return dict(sorted(reasons.items()))

    def _evaluate(
        self,
        changes: Mapping[str, int],
        *,
        phase: str,
        allow_affinity_expansion: bool,
        expansion_reason: str | None,
    ) -> _ChangeEvaluation | None:
        constraints = self.constraints
        if any(
            sid not in constraints.movable
            or self.assignment[sid] == target
            or target not in constraints.ssd_ids
            for sid, target in changes.items()
        ):
            return None
        if phase not in {"capacity", "write", "gc"}:
            raise ValueError(f"unknown Curve-cluster transition phase: {phase}")
        source_ssds = {self.assignment[sid] for sid in changes}
        directions = {ssd: self.primary_direction(ssd) for ssd in source_ssds}
        if phase == "gc" and any(direction is not None for direction in directions.values()):
            constraints.blocked_reason_counts["resource_repair_required"] += 1
            return None
        if phase != "gc" and any(direction != phase for direction in directions.values()):
            constraints.blocked_reason_counts["resource_direction_mismatch"] += 1
            return None
        ledger = constraints.capacity_ledger
        expansions = tuple(
            (sid, target, expansion_reason or "")
            for sid, target in changes.items()
            if target not in constraints.allowed_ssds(sid)
        )
        if expansions and (
            not allow_affinity_expansion
            or expansion_reason not in {"capacity_blocked", "write_load_blocked", "co_location_blocked"}
        ):
            constraints.blocked_reason_counts["affinity_domain_blocked"] += 1
            return None

        affected = set(changes.values()) | {
            self.assignment[sid] for sid in changes
        }
        loads = {ssd: self.loads[ssd] for ssd in affected}
        count_keys = {
            (constraints.group_by_segment[sid].group_id, ssd)
            for sid, target in changes.items()
            for ssd in (self.assignment[sid], target)
        }
        counts = {
            key: self.group_counts.get(key, 0) for key in count_keys
        }
        pools = {constraints.home_pool_by_ssd[ssd] for ssd in affected}
        usage = {pool: self.elastic_usage[pool] for pool in pools}
        for sid, target in changes.items():
            source = self.assignment[sid]
            group = constraints.group_by_segment[sid]
            resource = constraints.resources[sid]
            loads[source] = loads[source] - resource
            loads[target] = loads[target] + resource
            counts[(group.group_id, source)] -= 1
            counts[(group.group_id, target)] += 1
            if constraints.home_class_by_ssd[source] != group.placement_class_id:
                usage[constraints.home_pool_by_ssd[source]] -= 1
            if constraints.home_class_by_ssd[target] != group.placement_class_id:
                usage[constraints.home_pool_by_ssd[target]] += 1
        if any(counts[(constraints.group_by_segment[sid].group_id, target)]
               > constraints.group_by_segment[sid].co_location_limit
               for sid, target in changes.items()):
            constraints.blocked_reason_counts["co_location_limit_blocked"] += 1
            return None
        for group_id in {constraints.group_by_segment[sid].group_id for sid in changes}:
            group = constraints.group_by_id[group_id]
            before = self.group_spread(group_id)
            after = before + sum(int(counts[key] > 0) - int(self.group_counts[key] > 0)
                                 for key in count_keys if key[0] == group_id)
            if max(0, group.achievable_spread_ssds-after) > max(0, group.achievable_spread_ssds-before):
                constraints.blocked_reason_counts["class_volume_spread_blocked"] += 1
                return None
        config = constraints.balance_config
        for ssd, load in loads.items():
            if not preserved_resource_band(
                self.resource_ratios(ssd)[0],
                load.wss_blocks / self.mean_live_pages if self.mean_live_pages else 0.0,
                half_width=config.capacity_tolerance, tolerance=config.numerical_tolerance,
            ):
                constraints.blocked_reason_counts["live_capacity_band_blocked"] += 1
                return None
        capacity_required = bool(ledger) and any(
            self.loads[ssd].wss_blocks > ledger.limits[ssd].planned_pages
            and loads[ssd].wss_blocks < self.loads[ssd].wss_blocks
            for ssd in source_ssds
        )
        if ledger is not None:
            reason = ledger.evaluate(changes, required=capacity_required)
            if reason is not None:
                constraints.blocked_reason_counts[reason] += 1
                return None
        for pool, after in usage.items():
            before = self.elastic_usage[pool]
            limit = constraints.elastic_capacity_by_home_pool[pool]
            if (after > max(before, limit)
                    and not (expansions and allow_affinity_expansion and phase in {"capacity", "write"})):
                constraints.blocked_reason_counts["elastic_quota_blocked"] += 1
                return None
        write_load = constraints.historical_write.evaluate(changes, phase=phase)
        if not write_load.accepted:
            constraints.blocked_reason_counts[
                write_load.reason or "write_load_blocked"
            ] += 1
            return None
        live_sumsq = self._live_sumsq + sum(
            int(load.wss_blocks) ** 2 - int(self.loads[ssd].wss_blocks) ** 2
            for ssd, load in loads.items()
        )
        joint_score_after = self._joint_score(live_sumsq, write_load.mean_device_ratio_variance)
        if phase != "gc":
            for ssd in source_ssds:
                before = self.required_relief(ssd, phase)
                after = max(0.0, (
                    loads[ssd].wss_blocks - self._capacity_high[ssd]
                    if phase == "capacity" else
                    write_load.affected_devices[ssd].total_write_blocks
                    - self.mean_write_blocks * (1.0 + config.write_tolerance)
                ))
                scale = self.mean_live_pages if phase == "capacity" else self.mean_write_blocks
                if after >= before - config.numerical_tolerance * max(1.0, scale):
                    constraints.blocked_reason_counts["no_source_resource_relief"] += 1
                    return None
            if joint_score_after >= self.joint_score() - config.numerical_tolerance:
                constraints.blocked_reason_counts["no_joint_resource_improvement"] += 1
                return None
        affinity_delta = 0
        expansion_pairs = {(sid, target) for sid, target, _reason in expansions}
        for sid, target in changes.items():
            if sid not in constraints.bound_members:
                continue
            source = self.assignment[sid]
            before_bad = source not in constraints.allowed_ssds(sid)
            after_bad = (
                target not in constraints.allowed_ssds(sid)
                and (sid, target) not in expansion_pairs
            )
            affinity_delta += int(after_bad) - int(before_bad)
        # Expanding a group domain also legalizes its other current residents.
        affinity_delta -= sum(
            self.affinity_debt_counts[(constraints.group_by_segment[sid].group_id, target)]
            for sid, target, _reason in expansions
        )
        summary = PlacementSummary(
            affinity_debt=self.summary.affinity_debt + affinity_delta,
            co_location_excess=(
                self.summary.co_location_excess
                - self._q_excess({
                    key: self.group_counts.get(key, 0) for key in count_keys
                })
                + self._q_excess(counts)
            ),
            elastic_excess=(
                self.summary.elastic_excess
                - self._elastic_excess({
                    pool: self.elastic_usage[pool] for pool in pools
                })
                + self._elastic_excess(usage)
            ),
            capacity_pressure_pages=(self.summary.capacity_pressure_pages + sum(
                max(0.0, load.wss_blocks - self._capacity_high[ssd])
                - self.required_relief(ssd, "capacity") for ssd, load in loads.items()
            )),
            write_overloaded_ssds=self.summary.write_overloaded_ssds,
            write_excess=self.summary.write_excess,
            historical_max_to_mean=write_load.max_to_mean,
            historical_mean_ratio_variance=(
                write_load.mean_device_ratio_variance
            ),
            joint_resource_score=joint_score_after,
        )
        return _ChangeEvaluation(
            summary=summary,
            write_load=write_load,
            capacity_required=capacity_required,
            affinity_expansions=expansions,
        )

    def evaluate_move(
        self,
        segment_id: str,
        target_ssd: int,
        *,
        phase: str,
        allow_affinity_expansion: bool = False,
        expansion_reason: str | None = None,
    ) -> MoveEvaluation | None:
        change = self._evaluate(
            {segment_id: target_ssd},
            phase=phase,
            allow_affinity_expansion=allow_affinity_expansion,
            expansion_reason=expansion_reason,
        )
        if change is None:
            return None
        return MoveEvaluation(
            segment_id=segment_id,
            source_ssd=self.assignment[segment_id],
            target_ssd=target_ssd,
            phase=phase,
            summary=change.summary,
            write_load=change.write_load,
            joint_score_before=self.joint_score(),
            joint_score_after=change.summary.joint_resource_score,
            primary_direction=self.primary_direction(self.assignment[segment_id]),
            capacity_required=change.capacity_required,
            affinity_expansions=change.affinity_expansions,
        )

    def _apply(
        self,
        changes: Mapping[str, int],
        evaluation: MoveEvaluation,
    ) -> None:
        constraints = self.constraints
        if evaluation.write_load.ledger_version != constraints.historical_write.ledger_version:
            raise ValueError("cannot apply a stale placement evaluation")
        old_bad = {sid: sid in constraints.bound_members
                   and self.assignment[sid] not in constraints.allowed_ssds(sid) for sid in changes}
        if constraints.capacity_ledger:
            constraints.capacity_ledger.apply(
                changes, required=evaluation.capacity_required
            )
        constraints.historical_write.apply(evaluation.write_load)
        for sid, target, reason in evaluation.affinity_expansions:
            constraints.register_expansion(
                segment_id=sid,
                target_ssd=target,
                reason=reason,
            )
            constraints.protected_residence[sid] = target
            group = constraints.group_by_segment[sid]
            self.affinity_debt_counts[(group.group_id, target)] = 0
        for sid, target in changes.items():
            source = self.assignment[sid]
            group = constraints.group_by_segment[sid]
            resource = constraints.resources[sid]
            if old_bad[sid]:
                self.affinity_debt_counts[(group.group_id, source)] -= 1
            if sid in constraints.bound_members and target not in constraints.allowed_ssds(sid):
                self.affinity_debt_counts[(group.group_id, target)] += 1
            before_source = int(self.loads[source].wss_blocks)
            before_target = int(self.loads[target].wss_blocks)
            live = constraints.live_pages_by_segment[sid]
            self._live_sumsq += ((before_source - live) ** 2 + (before_target + live) ** 2
                                - before_source ** 2 - before_target ** 2)
            self.assignment[sid] = target
            self.segments_by_ssd[source].remove(sid)
            self.segments_by_ssd[target].add(sid)
            self.loads[source] = self.loads[source] - resource
            self.loads[target] = self.loads[target] + resource
            self.group_counts[(group.group_id, source)] -= 1
            self.group_counts[(group.group_id, target)] += 1
            if constraints.home_class_by_ssd[source] != group.placement_class_id:
                self.elastic_usage[constraints.home_pool_by_ssd[source]] -= 1
            if constraints.home_class_by_ssd[target] != group.placement_class_id:
                self.elastic_usage[constraints.home_pool_by_ssd[target]] += 1
        self.summary = replace(
            evaluation.summary,
            write_overloaded_ssds=sum(
                constraints.historical_write.device_over_high(ssd) for ssd in constraints.ssd_ids
            ),
            write_excess=self._write_excess(),
        )

    def validate_exact(self) -> None:
        """One full end-of-round audit, never a full member scan per move."""
        rebuilt = self._build_summary()
        if any(not (math.isclose(value, self.summary.to_dict()[key], rel_tol=1e-12, abs_tol=1e-9)
                    if isinstance(value, float) else value == self.summary.to_dict()[key])
               for key, value in rebuilt.to_dict().items()):
            raise RuntimeError("incremental placement summary is inconsistent")
        if self.assignment != self.constraints.historical_write.assignment:
            raise RuntimeError("placement and historical write mappings disagree")
        ledger = self.constraints.capacity_ledger
        if ledger is not None and self.assignment != ledger.assignment:
            raise RuntimeError("placement and capacity mappings disagree")
        loads = {ssd: ResourceVector() for ssd in self.constraints.ssd_ids}
        members = {ssd: set() for ssd in self.constraints.ssd_ids}
        counts, debts = Counter(), Counter()
        usage = dict.fromkeys(self.constraints.elastic_capacity_by_home_pool, 0)
        live = dict.fromkeys(loads, 0)
        for sid, ssd in self.assignment.items():
            loads[ssd] = loads[ssd] + self.constraints.resources[sid]
            members[ssd].add(sid)
            group = self.constraints.group_by_segment.get(sid)
            if group is not None:
                counts[(group.group_id, ssd)] += 1
                if sid in self.constraints.bound_members and ssd not in self.constraints.allowed_ssds(sid):
                    debts[(group.group_id, ssd)] += 1
                if self.constraints.home_class_by_ssd[ssd] != group.placement_class_id:
                    usage[self.constraints.home_pool_by_ssd[ssd]] += 1
            if ledger is not None:
                live[ssd] += ledger.live[sid]
        if loads != self.loads:
            raise RuntimeError("incremental placement resources are inconsistent")
        # Python 3.9 Counter equality distinguishes absent entries from zeros;
        # normalize zeros explicitly without masking negative counter bugs.
        if (members != self.segments_by_ssd
                or dict(counts) != {key: value for key, value in self.group_counts.items() if value}
                or dict(debts) != {key: value for key, value in self.affinity_debt_counts.items() if value}
                or usage != self.elastic_usage):
            raise RuntimeError("incremental placement membership counters are inconsistent")
        if self._live_sumsq != sum(int(load.wss_blocks) ** 2 for load in loads.values()):
            raise RuntimeError("incremental live-capacity variance is inconsistent")
        for ssd, load in loads.items():
            if not preserved_resource_band(
                self._initial_live[ssd] / self.mean_live_pages if self.mean_live_pages else 0.0,
                load.wss_blocks / self.mean_live_pages if self.mean_live_pages else 0.0,
                half_width=self.constraints.balance_config.capacity_tolerance,
                tolerance=self.constraints.balance_config.numerical_tolerance,
            ):
                raise RuntimeError("final live capacity violates its initial two-sided band")
        if ledger is not None and live != ledger.u:
            raise RuntimeError("incremental capacity totals are inconsistent")

    def apply_move(self, evaluation: MoveEvaluation) -> None:
        self._apply({evaluation.segment_id: evaluation.target_ssd}, evaluation)
