"""Pluggable role-generation contract used by replay and frozen audits."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from weave.roles.model import RoleAffinityAssessment, RoleCatalog, RoleGenerationRequest


class RoleGenerationError(RuntimeError):
    """Raised when a new catalog cannot be safely published."""


class RoleGenerator(ABC):
    name: str

    @abstractmethod
    def generate(self, request: RoleGenerationRequest) -> RoleCatalog:
        """Generate and independently verify one role-demand catalog."""

    @abstractmethod
    def assess(
        self, profiles: np.ndarray, catalog: RoleCatalog
    ) -> RoleAffinityAssessment:
        """Evaluate full-profile affinity using this backend's own semantics."""


__all__ = ["RoleGenerationError", "RoleGenerator"]
