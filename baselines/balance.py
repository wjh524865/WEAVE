"""baselines.balance: paper comparison implementation."""
from __future__ import annotations
from baselines.resources import BaselineSearchConfig
from baselines.resources import IncrementalResourceSearch
from weave.cluster.policies.migration.base import MigrationContext
from weave.cluster.model import MigrationPlan
from weave.cluster.policies.migration.base import MigrationPolicy
from dataclasses import dataclass
from dataclasses import field


@dataclass
class BalanceMigrationPolicy(MigrationPolicy):
    config: BaselineSearchConfig = field(default_factory=BaselineSearchConfig)
    objective: str = 'joint'
    name: str = 'balance'
    requires_profiles: bool = True
    requires_live_page_costs: bool = True
    requires_capacity_limits: bool = True
    enforces_nominal_capacity: bool = False

    def __post_init__(self):
        if self.objective not in {'joint', 'live'}:
            raise ValueError('Balance objective must be joint or live')

    def plan(self, context: MigrationContext) -> MigrationPlan:
        if not self.config.migration_is_due(context):
            return MigrationPlan(self.name, diagnostics={'skipped': 'migration_not_yet_allowed'})
        dimensions = (0,) if self.objective == 'live' else (0, 1)
        plan = IncrementalResourceSearch(
            context,
            self.config,
            balance_dimensions=dimensions,
        ).run(self.name)
        plan.diagnostics['balance_objective_mode'] = self.objective
        return plan
