"""Weave's role-guided policy for the cluster replay engine."""
from __future__ import annotations
from dataclasses import dataclass, field
from time import perf_counter
from typing import Sequence
from weave.cluster.model import MigrationMove, MigrationPlan
from weave.cluster.state import ClusterState
from weave.cluster.policies.migration.base import MigrationContext, MigrationPolicy
from weave.migrator.planner import ComponentMigrationPlanner

@dataclass
class WeaveMigrationPolicy(MigrationPolicy):
    """Plan from verified role catalogs and commit complete copy batches.

    The default follows the manuscript: neutral affinity 0.5 and retention of
    the total reference score. All migration copies, including within-domain moves, are charged.
    """
    component_planner: ComponentMigrationPlanner = field(
        default_factory=lambda: ComponentMigrationPlanner(neutral_affinity=0.5)
    )
    name: str = field(default="weave", init=False)
    requires_profiles: bool = field(default=True, init=False)
    requires_burst_history: bool = field(default=False, init=False)
    requires_live_page_costs: bool = field(default=True, init=False)
    requires_capacity_limits: bool = field(default=True, init=False)
    enforces_nominal_capacity: bool = field(default=False, init=False)

    def commit_moves(self, moves: Sequence[MigrationMove], *, state: ClusterState,
                     timestamp_us: int) -> None:
        self.component_planner.commit_moves(moves, state=state, timestamp_us=timestamp_us)

    def plan(self, context: MigrationContext) -> MigrationPlan:
        started = perf_counter()
        if context.role_catalog is None:
            raise ValueError("Weave requires a verified component-role catalog")
        if (context.role_catalog.backend != "component_roles"
                or context.role_catalog.verification.get("status") != "verified"):
            raise ValueError("Weave requires an independently verified component-role catalog")
        plan = self.component_planner.plan(context)
        return MigrationPlan(
            policy=plan.policy, moves=plan.moves, execution_batches=plan.execution_batches,
            diagnostics={**dict(plan.diagnostics), "planning_stage": "component_role_migration",
                         "planning_seconds": {"total": perf_counter() - started}},
        )
