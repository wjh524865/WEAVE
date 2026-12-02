"""baselines.resources: paper comparison implementation."""
from __future__ import annotations
from collections import Counter
from weave.cluster.policies.migration.base import MigrationContext
from weave.cluster.model import MigrationMove
from weave.cluster.model import MigrationPlan
from weave.cluster.migration import build_migration_batches
from dataclasses import dataclass
from weave.cluster.policies.migration.placement_resources import integer_balance_bounds
from weave.cluster.policies.migration.placement_resources import interval_violation
import math
import numpy as np


@dataclass(frozen=True)
class BaselineSearchConfig:
    capacity_tolerance: float = 0.01
    write_tolerance: float = 0.20
    max_evaluations: int = 200_000
    max_chain_segments: int = 3
    branching: int = 4
    improvement_tolerance: float = 1e-12
    first_migration_wss: float = 6.0
    profile_slot_wss: float = 0.1

    def __post_init__(self):
        for value in (self.capacity_tolerance, self.write_tolerance):
            if not math.isfinite(value) or not 0 < value < 1:
                raise ValueError('baseline resource tolerances must be in (0, 1)')
        for value in (self.max_evaluations, self.branching):
            if type(value) is not int or value <= 0:
                raise ValueError('baseline search budgets must be positive integers')
        if type(self.max_chain_segments) is not int or self.max_chain_segments not in (1, 2, 3):
            raise ValueError('baseline chains support 1, 2 or 3 Segments')
        if not math.isfinite(self.improvement_tolerance) or self.improvement_tolerance <= 0:
            raise ValueError('baseline improvement tolerance must be positive')
        if not math.isfinite(self.first_migration_wss) or self.first_migration_wss < 0:
            raise ValueError('baseline first migration WSS must be nonnegative')
        if not math.isfinite(self.profile_slot_wss) or self.profile_slot_wss <= 0:
            raise ValueError('baseline profile slot WSS must be positive')

    def migration_is_due(self, context: MigrationContext) -> bool:
        if not context.migration_allowed:
            return False
        snapshot = context.component_decision
        if snapshot is None:
            raise ValueError('periodic baselines require a causal turnover decision snapshot')
        end_wss = snapshot.resource_window_slots[1] * self.profile_slot_wss
        return end_wss + 1e-9 >= self.first_migration_wss


@dataclass(frozen=True)
class BaselineResources:
    ids: tuple[str, ...]
    ssds: tuple[int, ...]
    origin: np.ndarray
    writes: np.ndarray
    live: np.ndarray
    volume: tuple[str, ...]
    planned: np.ndarray
    execution: np.ndarray

    @classmethod
    def from_context(cls, context: MigrationContext):
        state, snapshot = context.state, context.component_decision
        if snapshot is None:
            raise ValueError('periodic baselines require a causal turnover decision snapshot')
        ids, ssds = tuple(sorted(state.assignments)), tuple(sorted(state.ssd_ids))
        if not ids or not ssds:
            raise ValueError('periodic baseline population must not be empty')
        if set(snapshot.segment_ids) != set(ids):
            raise ValueError('baseline snapshot must cover every resident Segment')
        if context.live_pages_by_segment is None or set(context.live_pages_by_segment) != set(ids):
            raise ValueError('baseline requires exact live pages for every resident')
        if context.capacity_limits_by_ssd is None or set(context.capacity_limits_by_ssd) != set(ssds):
            raise ValueError('baseline capacity contracts must cover every SSD')
        order = {sid: i for i, sid in enumerate(snapshot.segment_ids)}
        if any(snapshot.volume_ids[order[sid]] != state.segments[sid].volume_id for sid in ids):
            raise ValueError('baseline snapshot Volume identities differ from the current state')
        columns = {ssd: i for i, ssd in enumerate(ssds)}
        live = [context.live_pages_by_segment[sid] for sid in ids]
        if any(type(value) is not int or value < 0 for value in live):
            raise ValueError('baseline live-page costs must be nonnegative integers')
        origin = np.array([columns[state.assignments[sid]] for sid in ids], dtype=np.int64)
        return cls(ids, ssds, origin,
            np.array([snapshot.host_write_pages[order[sid]] for sid in ids], dtype=np.int64),
            np.array(live, dtype=np.int64),
            tuple(state.segments[sid].volume_id for sid in ids),
            np.array([context.capacity_limits_by_ssd[d].planned_pages for d in ssds], dtype=np.int64),
            np.array([context.capacity_limits_by_ssd[d].execution_pages for d in ssds], dtype=np.int64))


class IncrementalResourceSearch:
    """Search moves/swaps/short chains, retaining all background resource load.

    Optional class labels add full-curve affinity and per-Volume class spread.
    No FTL, future workload or physical-write estimate participates in planning.
    """

    def __init__(self, context, config, *, costs=None, classes=None, disk_classes=None, movable=None,
                 ensure_source_sweep=False, optimize_balance=True, balance_dimensions=(0, 1)):
        self.context, self.config = context, config
        self.optimize_balance = optimize_balance
        self.balance_dimensions = tuple(int(value) for value in balance_dimensions)
        if (not self.balance_dimensions
                or len(set(self.balance_dimensions)) != len(self.balance_dimensions)
                or any(value not in (0, 1) for value in self.balance_dimensions)):
            raise ValueError('balance dimensions must be a nonempty subset of live and writes')
        self.repair_only = False
        self.repair_summary = None
        self.data = r = BaselineResources.from_context(context)
        self.mapping = r.origin.copy()
        self.count, self.devices = len(r.ids), len(r.ssds)
        self.resources = np.column_stack((r.live, r.writes))
        self.loads = np.zeros((self.devices, 2), dtype=np.int64)
        np.add.at(self.loads, self.mapping, self.resources)
        if np.any(self.loads[:, 0] > r.execution):
            raise ValueError('baseline checkpoint exceeds execution capacity')
        self.means = self.resources.sum(axis=0).astype(float) / self.devices
        self.scales = np.maximum(self.means, 1.0)
        self.bounds = (integer_balance_bounds(r.live, self.devices, config.capacity_tolerance),
                       integer_balance_bounds(r.writes, self.devices, config.write_tolerance))
        self.movable = np.ones(self.count, dtype=bool) if movable is None else np.asarray(movable, dtype=bool)
        self.costs = np.zeros((self.count, self.devices)) if costs is None else np.asarray(costs, dtype=float)
        self.classes = None if classes is None else np.asarray(classes, dtype=np.int64)
        self.disk_classes = None if disk_classes is None else np.asarray(disk_classes, dtype=np.int64)
        if self.costs.shape != (self.count, self.devices) or not np.isfinite(self.costs).all():
            raise ValueError('baseline affinity costs are malformed')
        if self.movable.shape != (self.count,):
            raise ValueError('baseline movable mask is malformed')
        if self.classes is not None and (self.classes.shape != (self.count,) or self.disk_classes is None
                                        or self.disk_classes.shape != (self.devices,)):
            raise ValueError('baseline class labels are malformed')
        self.members = [set(np.flatnonzero(self.mapping == d).tolist()) for d in range(self.devices)]
        self.occupancy = Counter((self._key(i), int(d)) for i, d in enumerate(self.mapping))
        self.population = Counter(self._key(i) for i in range(self.count))
        self.domains = {key: tuple(range(self.devices)) if self.classes is None or key[1] < 0
                        else tuple(np.flatnonzero(self.disk_classes == key[1]).tolist()) for key in self.population}
        self.write_scale = max(1, int(r.writes.sum()))
        self._blocker_cache = {}
        self.required_spread = {key: min(n, len(self._domain(key))) for key, n in self.population.items()}
        self.spread = {key: sum(self.occupancy[key, d] > 0 for d in range(self.devices))
                       for key in self.population}
        self.used: set[int] = set()
        self.units: list[tuple[dict[int, int], str]] = []
        self.evaluations = 0
        self.evaluation_limit = config.max_evaluations
        self.ensure_source_sweep = ensure_source_sweep
        self.visited_rows = set()
        self.direct_resource_filtered = 0
        self.visited_sources = 0
        self.metrics = self._metrics()
        self.initial = self.summary()

    def _key(self, row):
        return (self.data.volume[row], -1 if self.classes is None else int(self.classes[row]))

    def _domain(self, key):
        return self.domains[key]

    def _violation(self, load, disk):
        return np.array([interval_violation(load[0], self.bounds[0][0], min(self.bounds[0][1], self.data.planned[disk])),
                         interval_violation(load[1], *self.bounds[1])], dtype=float)

    def _balance(self, load):
        value = np.divide(load - self.means, self.scales)
        value[self.means == 0] = 0
        selected = value[list(self.balance_dimensions)]
        return float(np.dot(selected, selected) / self.devices)

    def _metrics(self):
        debt = sum(float(np.sum(self._violation(load, d) / self.scales)) for d, load in enumerate(self.loads))
        spread = 0 if self.classes is None else sum(max(0, self.required_spread[k] - value)
                    for k, value in self.spread.items() if k[1] >= 0)
        affinity = float(sum(self.data.writes[i] * self.costs[i, int(d)] for i, d in enumerate(self.mapping)))
        return (debt, float(spread), affinity / self.write_scale,
                sum(self._balance(load) for load in self.loads) if self.optimize_balance else 0.0)

    def _better(self, metrics):
        if self.repair_only:
            return metrics[0] < self.metrics[0] - self.config.improvement_tolerance
        for a, b in zip(metrics, self.metrics):
            if a < b - self.config.improvement_tolerance:
                return True
            if a > b + self.config.improvement_tolerance:
                return False
        return False

    def probe(self, changes):
        if self.evaluations >= self.evaluation_limit:
            return None
        self.evaluations += 1
        changes = {i: d for i, d in changes.items() if int(self.mapping[i]) != d}
        if not changes or any(i in self.used or not self.movable[i] for i in changes):
            return None
        delta, incoming, counts = {}, Counter(), Counter()
        affinity = 0.0
        for i, target in changes.items():
            source = int(self.mapping[i])
            for disk, sign in ((source, -1), (target, 1)):
                delta.setdefault(disk, np.zeros(2, dtype=np.int64))
                delta[disk] += sign * self.resources[i]
                counts[self._key(i), disk] += sign
            incoming[target] += int(self.data.live[i])
            affinity += int(self.data.writes[i]) * (self.costs[i, target] - self.costs[i, source])
        debt_delta = balance_delta = 0.0
        for d, increment in delta.items():
            before, after = self.loads[d], self.loads[d] + increment
            if (np.any(after < 0) or before[0] + incoming[d] > self.data.execution[d]
                    or (after[0] > self.data.planned[d] and after[0] >= before[0])):
                return None
            old_v, new_v = self._violation(before, d), self._violation(after, d)
            if np.any(new_v > old_v):
                return None
            debt_delta += float(np.sum((new_v - old_v) / self.scales))
            if self.optimize_balance:
                balance_delta += self._balance(after) - self._balance(before)
        spread_delta = 0
        for key in {key for key, _ in counts}:
            # A resource-repair spill remains a member of its curve class.
            # Count actual SSDs, independently of preferred Home residency.
            domain = range(self.devices)
            change = sum(int(self.occupancy[key, d] + counts[key, d] > 0) - int(self.occupancy[key, d] > 0)
                         for d in domain if counts[key, d])
            if self.classes is not None and key[1] >= 0:
                before_deficit = max(0, self.required_spread[key] - self.spread[key])
                after_deficit = max(0, self.required_spread[key] - self.spread[key] - change)
                if after_deficit > before_deficit:
                    return None
                spread_delta += after_deficit - before_deficit
                limit = math.ceil(self.population[key] / max(1, len(self._domain(key))))
                for d in domain:
                    if counts[key, d] > 0 and self.occupancy[key, d] + counts[key, d] > max(limit, self.occupancy[key, d]):
                        return None
            elif change < 0:
                return None
        result = (self.metrics[0] + debt_delta, self.metrics[1] + spread_delta,
                  self.metrics[2] + affinity / self.write_scale, self.metrics[3] + balance_delta)
        if not self._better(result):
            return None
        return result, sum(int(self.data.live[i]) for i in changes), tuple(sorted(changes.items()))

    def apply(self, changes, result):
        for i, target in changes.items():
            source = int(self.mapping[i])
            if source == target:
                continue
            self.loads[source] -= self.resources[i]
            self.loads[target] += self.resources[i]
            key = self._key(i)
            for d, sign in ((source, -1), (target, 1)):
                old = self.occupancy[key, d]
                self.occupancy[key, d] += sign
                self.spread[key] += int(self.occupancy[key, d] > 0) - int(old > 0)
            self.members[source].remove(i)
            self.members[target].add(i)
            self.mapping[i] = target
            self.used.add(i)
            self._blocker_cache.pop(source, None)
            self._blocker_cache.pop(target, None)
        self.metrics = result[0]
        self.units.append((dict(changes), f'baseline-unit-{len(self.units)}'))

    def targets(self, row):
        def key(d):
            if self.repair_only:
                return (float(np.sum(self.loads[d] / self.scales)),
                        self.occupancy[self._key(row), d], d)
            domain = self._domain(self._key(row))
            return (int(self.classes is not None and d not in domain),
                    self.costs[row, d], self.occupancy[self._key(row), d],
                    float(np.sum(self.loads[d] / self.scales)), d)
        return sorted((d for d in range(self.devices) if d != self.mapping[row]), key=key)

    def blockers(self, disk):
        if disk not in self._blocker_cache:
            self._blocker_cache[disk] = sorted(
                (i for i in self.members[disk] if self.movable[i] and i not in self.used),
                key=lambda i: (-float(np.sum(self.resources[i] / self.scales)), self.data.ids[i]))[:self.config.branching]
        return self._blocker_cache[disk]

    def _choose(self, candidates):
        best = None
        for changes in candidates:
            result = self.probe(changes)
            if result is not None:
                better = best is None
                if best is not None:
                    for a, b in zip(result[0], best[0][0]):
                        if abs(a - b) > self.config.improvement_tolerance:
                            better = a < b
                            break
                    else:
                        better = result[1:] < best[0][1:]
                if better:
                    best = (result, changes)
            if self.evaluations >= self.evaluation_limit:
                break
        return best

    def direct_resource_targets(self, row, targets):
        """Vectorized necessary resource gates; Volume and objective stay in probe."""
        source = int(self.mapping[row])
        low = np.array([self.bounds[0][0], self.bounds[1][0]])
        high = np.array([self.bounds[0][1], self.bounds[1][1]])
        after_source = self.loads[source] - self.resources[row]
        if (np.any(after_source < np.minimum(low, self.loads[source]))
                or np.any(after_source > np.maximum(high, self.loads[source]))):
            self.direct_resource_filtered += len(targets)
            return []
        received = self.loads + self.resources[row]
        feasible = np.all(received <= np.maximum(high, self.loads), axis=1)
        feasible &= received[:, 0] <= self.data.planned
        feasible &= received[:, 0] <= self.data.execution
        result = [d for d in targets if feasible[d]]
        self.direct_resource_filtered += len(targets) - len(result)
        return result

    def run(self, policy):
        def root_priority(i):
            disk = int(self.mapping[i])
            copy = max(1, int(self.data.live[i]))
            pressure = float(np.sum(self._violation(self.loads[disk], disk) / self.scales))
            dimensions = list(self.balance_dimensions)
            gradient = float(np.dot(
                ((self.loads[disk] - self.means) / self.scales)[dimensions],
                (self.resources[i] / self.scales)[dimensions],
            ))
            if self.repair_only:
                return (-pressure, -gradient / copy, copy, self.data.ids[i])
            key = self._key(i)
            spread_debt = (max(0, self.required_spread[key] - self.spread[key])
                           if self.classes is not None and key[1] >= 0 else 0)
            duplicate = self.occupancy[key, disk] if spread_debt else 0
            return (-spread_debt, -pressure, -duplicate,
                    -float(self.costs[i, disk] * self.data.writes[i]) / copy,
                    -gradient / copy, copy, self.data.ids[i])
        order = sorted((i for i in range(self.count) if self.movable[i]), key=root_priority)
        # Curve placement reserves part of the same total budget for conditional
        # post-placement repair. It never changes class identities or Home quotas.
        repair_reserve = (min(self.config.max_evaluations // 4,
                              max(0, self.config.max_evaluations - len(order)))
                          if not self.optimize_balance else 0)
        placement_limit = self.config.max_evaluations - repair_reserve
        for position, i in enumerate(order):
            if self.evaluations >= placement_limit:
                break
            if i in self.used or not self.movable[i]:
                continue
            self.visited_sources += 1
            self.visited_rows.add(i)
            if self.ensure_source_sweep:
                allowance = max(1, (placement_limit - self.evaluations) // (len(order) - position))
                self.evaluation_limit = min(placement_limit, self.evaluations + allowance)
            self.search_source(i)
        if repair_reserve:
            before_debt = self.metrics[0]
            before_evaluations, before_moves = self.evaluations, len(self.used)
            self.repair_only = True
            self.evaluation_limit = self.config.max_evaluations
            if before_debt > self.config.improvement_tolerance:
                for i in sorted((i for i in order if i not in self.used), key=root_priority):
                    if (self.evaluations >= self.config.max_evaluations
                            or self.metrics[0] <= self.config.improvement_tolerance):
                        break
                    self.visited_sources += 1
                    self.visited_rows.add(i)
                    self.search_source(i)
            self.repair_only = False
            self.repair_summary = {'triggered': before_debt > self.config.improvement_tolerance,
                'resource_debt_before': before_debt, 'resource_debt_after': self.metrics[0],
                'candidate_evaluations': self.evaluations - before_evaluations,
                'moved_segments': len(self.used) - before_moves,
                'reserved_evaluations': repair_reserve}
        return self.plan(policy)

    def search_source(self, i):
        targets = self.targets(i)
        direct = self.direct_resource_targets(i, targets) if self.ensure_source_sweep else targets
        best = self._choose(({i: d} for d in direct))
        if best is None and self.config.max_chain_segments >= 2:
            source = int(self.mapping[i])
            def chains():
                for d in targets:
                    for j in self.blockers(d):
                        yield {i: d, j: source}
                        for third in self.targets(j)[:self.config.branching]:
                            if third in (source, d):
                                continue
                            yield {i: d, j: third}
                            if self.config.max_chain_segments == 3:
                                for k in self.blockers(third):
                                    if k != i:
                                        yield {i: d, j: third, k: source}
            best = self._choose(chains())
        if best is not None:
            self.apply(best[1], best[0])

    def summary(self):
        values = {}
        for dim, label in enumerate(('live', 'writes')):
            mean = self.means[dim]
            deviation = self.loads[:, dim] / mean - 1 if mean else np.zeros(self.devices)
            values[label] = {'cv': float(np.sqrt(np.mean(deviation ** 2))),
                             'max_relative_deviation': float(np.max(np.abs(deviation))),
                             'by_ssd': {str(d): int(self.loads[c, dim]) for c, d in enumerate(self.data.ssds)}}
        return {**values, 'resource_debt': self.metrics[0], 'spread_deficit': self.metrics[1],
                'affinity_cost': self.metrics[2],
                'balance_objective': sum(self._balance(load) for load in self.loads),
                'balance_dimensions': tuple(
                    ('live', 'writes')[dimension]
                    for dimension in self.balance_dimensions
                )}

    def plan(self, policy):
        moves = []
        for changes, unit in self.units:
            for i, target in sorted(changes.items()):
                if target == self.data.origin[i]:
                    continue
                moves.append(MigrationMove(self.data.ids[i], self.data.ssds[int(self.data.origin[i])],
                    self.data.ssds[target], int(self.data.live[i]), reason=policy,
                    diagnostics={'atomic_unit_id': unit}))
        diagnostics = {'before': self.initial, 'after': self.summary(), 'candidate_evaluations': self.evaluations,
                       'stop_reason': 'evaluation_budget' if self.evaluations >= self.config.max_evaluations else 'completed_source_sweep',
                       'search_units': len(self.units),
                       'source_candidates_visited': self.visited_sources,
                       'source_candidates_covered': len(self.visited_rows | self.used),
                       'source_sweep_reserved': self.ensure_source_sweep,
                       'active_balance_optimization': self.optimize_balance,
                       'post_placement_resource_repair': self.repair_summary,
                       'direct_resource_filtered': self.direct_resource_filtered,
                       'movable_segments': int(self.movable.sum())}
        if not np.allclose(self.metrics, self._metrics(), rtol=0, atol=1e-8):
            raise RuntimeError('baseline incremental resource metrics do not conserve')
        raw = MigrationPlan(policy, tuple(moves), diagnostics)
        schedule = build_migration_batches(self.context.state, raw,
            live_pages_by_segment=self.context.live_pages_by_segment,
            execution_limits_by_ssd={d: int(self.data.execution[c]) for c, d in enumerate(self.data.ssds)},
            planned_limits_by_ssd={d: int(self.data.planned[c]) for c, d in enumerate(self.data.ssds)},
            enforce_nominal_capacity=False)
        if schedule.delayed_moves:
            raise RuntimeError('baseline plan could not be completely scheduled safely')
        return MigrationPlan(policy, tuple(m for b in schedule.batches for m in b.moves), diagnostics,
                             tuple(tuple(m.segment_id for m in b.moves) for b in schedule.batches))
