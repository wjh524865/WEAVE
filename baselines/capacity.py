"""baselines.capacity: paper comparison implementation."""
from __future__ import annotations
from weave.cluster.state import ClusterState
from fractions import Fraction
from typing import Mapping
from weave.simulator.capacity import SSDCapacityContract
import math


def exact_live_counts(state: ClusterState, live: Mapping[str, int]) -> dict[str, int]:
    if set(live) != set(state.assignments):
        raise ValueError("checkpoint live-page counts must exactly cover mapped Segments")
    if any(type(value) is not int or value < 0 for value in live.values()):
        raise ValueError("checkpoint live-page counts must be non-negative integers")
    return dict(live)


class CapacityLedger:
    """Mutable exact live ledger; relative bands are frozen round diagnostics.

The joint admission model owns resource balance. This ledger checks the
independent physical constraints and never credits outgoing pages toward the
copy-before-delete peak of the same action.
"""

    def __init__(
        self, *, state: ClusterState, live: Mapping[str, int],
        limits: Mapping[int, SSDCapacityContract], capacity_tolerance: float = 0.05,
    ) -> None:
        self.state = state
        self.live = exact_live_counts(state, live)
        if set(limits) != set(state.ssd_ids):
            raise ValueError("capacity contracts must exactly cover SSDs")
        if not math.isfinite(capacity_tolerance) or not 0 <= capacity_tolerance < 1:
            raise ValueError("capacity tolerance must be finite and in [0, 1)")
        for limit in limits.values():
            if not 0 < limit.planned_pages <= limit.execution_pages <= limit.physical_pages:
                raise ValueError("capacity contract requires 0 < P <= E <= C")
        self.limits = dict(limits)
        self.assignment = dict(state.assignments)
        self.u = dict.fromkeys(state.ssd_ids, 0)
        self.members = {ssd: set() for ssd in state.ssd_ids}
        for sid, ssd in self.assignment.items():
            self.u[ssd] += self.live[sid]
            self.members[ssd].add(sid)
        if any(self.u[ssd] > limits[ssd].execution_pages for ssd in limits):
            raise ValueError("checkpoint live pages already exceed execution capacity E")
        self.total_live_pages = sum(self.u.values())
        self.total_planned_pages = sum(limit.planned_pages for limit in limits.values())
        self.planned_headroom_pages = max(0, self.total_planned_pages - self.total_live_pages)
        mean = Fraction(self.total_live_pages, len(limits))
        tolerance = Fraction(str(capacity_tolerance))
        self.high = {
            ssd: min(limit.planned_pages, math.floor(mean * (1 + tolerance)))
            for ssd, limit in limits.items()
        }
        self.low = {ssd: math.ceil(mean * (1 - tolerance)) for ssd in limits}
        self.minimum_residual_pressure_pages = max(0, self.total_live_pages - sum(self.high.values()))

    def pressure(self, ssd: int) -> int:
        return self.u[ssd]

    def unresolved(self) -> tuple[int, ...]:
        return tuple(sorted(ssd for ssd in self.u if self.u[ssd] > self.high[ssd]))

    def residual_pressure(self, changes: Mapping[str, int] | None = None) -> int:
        delta: dict[int, int] = {}
        for sid, target in (changes or {}).items():
            source = self.assignment[sid]
            delta[source] = delta.get(source, 0) - self.live[sid]
            delta[target] = delta.get(target, 0) + self.live[sid]
        return sum(max(0, self.u[ssd] + delta.get(ssd, 0) - self.high[ssd]) for ssd in self.u)

    def evaluate(self, changes: Mapping[str, int], *, required: bool = False) -> str | None:
        after: dict[int, int] = {}
        incoming: dict[int, int] = {}
        for sid, target in changes.items():
            if sid not in self.assignment or target not in self.limits:
                return "unknown_segment_or_device"
            source = self.assignment[sid]
            if source == target:
                continue
            after.setdefault(source, self.u[source])
            after.setdefault(target, self.u[target])
            after[source] -= self.live[sid]
            after[target] += self.live[sid]
            incoming[target] = incoming.get(target, 0) + self.live[sid]
        for ssd, pages in after.items():
            limit = self.limits[ssd]
            if self.u[ssd] + incoming.get(ssd, 0) > limit.execution_pages:
                return "migration_peak_overflow"
            if pages > limit.planned_pages and not (required and pages < self.u[ssd]):
                return "planned_live_capacity_blocked"
        return None

    def apply(self, changes: Mapping[str, int], *, required: bool = False) -> None:
        reason = self.evaluate(changes, required=required)
        if reason:
            raise ValueError(f"unsafe capacity action: {reason}")
        for sid, target in changes.items():
            source = self.assignment[sid]
            if source == target:
                continue
            self.u[source] -= self.live[sid]
            self.u[target] += self.live[sid]
            self.members[source].remove(sid)
            self.members[target].add(sid)
            self.assignment[sid] = target

    def snapshot(self) -> dict[int, dict]:
        return {ssd: {
            "physical_pages": limit.physical_pages,
            "execution_pages": limit.execution_pages,
            "planned_pages": limit.planned_pages,
            "live_pages": self.u[ssd],
            "pressure_pages": self.u[ssd],
            "high_pages": self.high[ssd], "low_pages": self.low[ssd],
            "planned_live_overflow_pages": max(0, self.u[ssd] - limit.planned_pages),
            "residual_pressure_pages": max(0, self.u[ssd] - self.high[ssd]),
        } for ssd, limit in sorted(self.limits.items())}
