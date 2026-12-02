"""Interfaces for periodic cluster migration policies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Sequence, TYPE_CHECKING

from weave.cluster.model import MigrationMove, MigrationPlan
from weave.cluster.state import ClusterState

if TYPE_CHECKING:
    from weave.simulator.capacity import SSDCapacityContract
    from weave.profiler import SegmentProfileEvidence
    from weave.profiler.source import RetentionBatch
    from weave.profiler import ComponentDecisionSnapshot
    from weave.cluster.temporal_load import HostWriteBurstSnapshot
    from weave.roles import RoleCatalog


@dataclass(frozen=True)
class MigrationContext:
    """Inputs available to periodic migration planning."""

    state: ClusterState
    profile_evidence: Mapping[str, "SegmentProfileEvidence"] = field(
        default_factory=dict
    )
    host_burst_snapshot: "HostWriteBurstSnapshot | None" = None
    live_pages_by_segment: Mapping[str, int] | None = None
    decision_timestamp_us: int | None = None
    epoch_index: int | None = None
    capacity_limits_by_ssd: Mapping[int, "SSDCapacityContract"] | None = None
    scheduling_interval_us: int | None = None
    retention_batch: "RetentionBatch | None" = None
    role_catalog: "RoleCatalog | None" = None
    component_decision: "ComponentDecisionSnapshot | None" = None
    migration_allowed: bool = True


class MigrationPolicy(ABC):
    """Generate cluster-level migration intent from an existing mapping."""

    name: str
    requires_profiles: bool = True
    requires_burst_history: bool = False
    requires_live_page_costs: bool = False
    requires_capacity_limits: bool = False
    enforces_nominal_capacity: bool = True
    max_epoch_execution_batches: int | None = None

    def commit_moves(
        self, moves: Sequence[MigrationMove], *, state: ClusterState, timestamp_us: int,
    ) -> None:
        """Observe only actions whose SSD barrier and mapping commit succeeded."""

    def plan_continuation(self, *, state: ClusterState, timestamp_us: int,
                          completed_plan: MigrationPlan) -> MigrationPlan | None:
        """Optionally plan a dependent stage after the prior physical commit."""
        return None

    @abstractmethod
    def plan(self, context: MigrationContext) -> MigrationPlan:
        """Return a migration plan without executing it."""
