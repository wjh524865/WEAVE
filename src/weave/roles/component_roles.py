"""Public component-role generator and its matching affinity semantics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from weave.roles.base import RoleGenerator
from weave.roles.components import build_behavior_atoms, discover_role_candidates
from weave.roles.model import RoleAffinityAssessment, RoleCatalog, RoleGenerationConfig, RoleGenerationRequest


@dataclass(frozen=True)
class ComponentRoleGenerator(RoleGenerator):
    """Generate a small role dictionary from exact component-signature atoms."""

    config: RoleGenerationConfig = field(default_factory=RoleGenerationConfig)
    name: str = "component_roles"

    def generate(self, request: RoleGenerationRequest) -> RoleCatalog:
        # Solver loading is deferred so no-migration/control entrypoints do not
        # import SciPy merely because the role plugin is registered.
        from weave.roles.allocation import allocate_role_supply

        atoms = build_behavior_atoms(request, self.config)
        atoms, candidates, removed = discover_role_candidates(
            atoms, request, self.config
        )
        naming = request.mature & request.known_profile & (
            request.host_write_pages > 0
        )
        return allocate_role_supply(
            request=request,
            config=self.config,
            atoms=atoms,
            candidates=candidates,
            diagnostics={
                "resident_segment_count": len(request.segment_ids),
                "mature_active_segment_count": int(naming.sum()),
                "known_profile_segment_count": int(request.known_profile.sum()),
                "raw_candidate_count": len(candidates) + len(removed),
                "redundant_candidates": list(removed),
                "unknown_or_inactive_resource_member_count": int((~naming).sum()),
            },
        )

    def assess(
        self, profiles: np.ndarray, catalog: RoleCatalog
    ) -> RoleAffinityAssessment:
        values = np.asarray(profiles, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(catalog.component_labels):
            raise ValueError("assessment profiles do not match the role representation")
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise ValueError("assessment profiles must be finite and nonnegative")
        mass = values.sum(axis=1)
        known = mass > 0
        if np.any(np.abs(mass[known] - 1.0) > 1e-8):
            raise ValueError("known assessment profiles must retain unit mass")
        coverage = np.zeros((len(values), len(catalog.roles)), dtype=np.float64)
        for role_index, role in enumerate(catalog.roles):
            coverage[:, role_index] = values[:, list(role.component_indices)].sum(
                axis=1
            )
        compatible = known[:, None] & (
            coverage >= catalog.config.minimum_compatibility - 1e-12
        )
        contribution = coverage - catalog.config.minimum_core_quality
        contribution[~known, :] = -catalog.config.minimum_core_quality
        return RoleAffinityAssessment(
            role_ids=tuple(role.role_id for role in catalog.roles),
            coverage=coverage,
            compatible=compatible,
            structural_contribution=contribution,
        )


__all__ = ["ComponentRoleGenerator"]
