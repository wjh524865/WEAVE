"""Role-guided reference planning, minimum-copy selection, and safe batches."""
from .model import ComponentMigrationConfig, AffinityPlacementProblem
from .planner import ComponentMigrationPlanner
from .placement import ComponentRoleDeployment, deploy_component_roles
from .policy import WeaveMigrationPolicy

__all__ = ["ComponentMigrationConfig", "AffinityPlacementProblem", "ComponentMigrationPlanner",
           "ComponentRoleDeployment", "deploy_component_roles", "WeaveMigrationPolicy"]
