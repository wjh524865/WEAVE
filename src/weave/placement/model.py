"""Shared models for Segment-to-SSD placement decisions."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from weave.features.profile import SegmentProfile

if TYPE_CHECKING:
    from weave.simulator import PreparedReplaySource
    from weave.placement.problem import ConstraintReport, PlacementProblem

@dataclass
class SegmentSpec:
    """A Segment available for placement."""
    volume_id: str
    segment_index: int
    temp_path: Path
    profile: Optional[SegmentProfile] = None
    allocated_capacity_blocks: int = 0
    replay_source: Optional["PreparedReplaySource"] = None

    @property
    def stable_id(self) -> str:
        """Return the stable Segment identifier used by traces and profiles."""
        return f"{self.volume_id}/seg_{self.segment_index:03d}"


@dataclass(frozen=True)
class SSDDeviceSpec:
    """Nominal placement capacity and optional fixed physical SSD geometry.

    user_capacity_blocks bounds nominal allocation. physical_capacity_blocks
    defines simulated flash capacity, which can differ under overcommitment.
    When physical capacity is None, simulation derives it from the device's
    actual working set and the common OP ratio.
    """
    ssd_id: int
    user_capacity_blocks: int
    physical_capacity_blocks: Optional[int]

    def __post_init__(self) -> None:
        if self.ssd_id < 0:
            raise ValueError("ssd_id must be non-negative")
        if self.user_capacity_blocks <= 0:
            raise ValueError("user_capacity_blocks must be positive")
        if (
            self.physical_capacity_blocks is not None
            and self.physical_capacity_blocks <= 0
        ):
            raise ValueError("physical_capacity_blocks must be positive")


@dataclass
class SSDAllocation:
    """Segments assigned to one SSD."""
    ssd_id: int
    segments: List[SegmentSpec] = field(default_factory=list)
    user_capacity_blocks: Optional[int] = None
    physical_capacity_blocks: Optional[int] = None
    predicted_waf: Optional[float] = None

    def total_wss(self) -> int:
        return sum(s.profile.unique_vbas_est for s in self.segments if s.profile)

    def total_write_blocks(self) -> int:
        return sum(s.profile.write_blocks for s in self.segments if s.profile)

    def total_allocated_capacity_blocks(self) -> int:
        return sum(s.allocated_capacity_blocks for s in self.segments)

    def predicted_physical_writes(self) -> Optional[float]:
        if self.predicted_waf is None:
            return None
        return self.predicted_waf * self.total_write_blocks()


@dataclass
class PlacementPlan:
    """A complete Segment placement plan."""
    ssds: List[SSDAllocation]
    predicted_total_physical_writes: Optional[float] = None
    predicted_cluster_waf: Optional[float] = None
    solver_status: str = ""
    optimality_proven: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class PlacementStrategy(ABC):
    """Common interface for every upper-level Segment-to-SSD strategy."""

    name: str

    @abstractmethod
    def place(self, problem: "PlacementProblem") -> "PlacementResult":
        """Solve one fully specified placement problem."""
        ...


@dataclass
class PlacementResult:
    """Uniform strategy result, including feasibility and diagnostics."""

    status: str
    strategy: str
    problem: "PlacementProblem"
    plan: Optional[PlacementPlan] = None
    constraint_report: Optional["ConstraintReport"] = None
    message: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.plan is not None and bool(
            self.constraint_report and self.constraint_report.feasible
        )

    def to_dict(self) -> dict:
        payload: Dict[str, Any] = {
            "status": self.status,
            "strategy": self.strategy,
            "feasible": self.feasible,
            "message": self.message,
            "guardrails": {
                "metric": "max_relative_deviation",
                "epsilon_capacity": self.problem.guardrails.epsilon_capacity,
                "epsilon_wss": self.problem.guardrails.epsilon_wss,
                "epsilon_write": self.problem.guardrails.epsilon_write,
                "infeasible_policy": "fail_without_relaxation",
            },
            "diagnostics": self.diagnostics,
        }
        if self.plan is None or self.constraint_report is None:
            return payload

        payload.update({
            "optimality_proven": self.plan.optimality_proven,
            "predicted_total_physical_writes": (
                self.plan.predicted_total_physical_writes
            ),
            "predicted_cluster_waf": self.plan.predicted_cluster_waf,
            "ssds": [],
        })
        for allocation, device, load, bounds, deviation in zip(
            self.plan.ssds,
            self.problem.devices,
            self.constraint_report.loads,
            self.constraint_report.bounds,
            self.constraint_report.relative_deviations,
        ):
            payload["ssds"].append({
                "ssd_id": device.ssd_id,
                "user_capacity_blocks": device.user_capacity_blocks,
                "physical_capacity_blocks": device.physical_capacity_blocks,
                "segments": [
                    segment.stable_id for segment in allocation.segments
                ],
                "loads": load.to_dict(),
                "targets": bounds.target.to_dict(),
                "lower_bounds": bounds.lower.to_dict(),
                "upper_bounds": bounds.upper.to_dict(),
                "relative_deviations": deviation.to_dict(),
                "predicted_waf": allocation.predicted_waf,
                "predicted_physical_writes": (
                    allocation.predicted_physical_writes()
                ),
            })
        return payload
