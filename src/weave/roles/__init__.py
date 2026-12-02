"""Public interfaces for weave.roles."""

from weave.roles.component_roles import ComponentRoleGenerator
from weave.roles.model import NeutralDemand
from weave.roles.activation import RoleActivationConfig
from weave.roles.activation import RoleActivationDecision
from weave.roles.activation import RoleActivationGate
from weave.roles.model import RoleCatalog
from weave.roles.model import RoleDefinition
from weave.roles.model import RoleGenerationConfig
from weave.roles.model import RoleGenerationRequest
from weave.roles.base import RoleGenerator

__all__ = ['ComponentRoleGenerator', 'NeutralDemand', 'RoleActivationConfig', 'RoleActivationDecision', 'RoleActivationGate', 'RoleCatalog', 'RoleDefinition', 'RoleGenerationConfig', 'RoleGenerationRequest', 'RoleGenerator']
