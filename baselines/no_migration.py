"""No-op migration baseline."""
from __future__ import annotations

from dataclasses import dataclass

from weave.cluster.model import MigrationPlan
from weave.cluster.policies.migration.base import MigrationContext, MigrationPolicy


@dataclass(frozen=True)
class NoMigrationPolicy(MigrationPolicy):
    """Keep the current mapping unchanged."""

    name: str = "no_migration"
    requires_profiles: bool = False

    def plan(self, context: MigrationContext) -> MigrationPlan:
        return MigrationPlan(
            policy=self.name,
            diagnostics={
                "segments": len(context.state.segments),
                "ssds": len(context.state.devices),
            },
        )
