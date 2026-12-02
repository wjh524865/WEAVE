"""Assign catalog role slots to physical SSDs by retained compatible live data."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import numpy as np

from weave.roles import ComponentRoleGenerator, RoleCatalog
from weave.cluster.state import ClusterState
from weave.cluster.policies.migration.matching import maximum_weight_assignment


NEUTRAL_ROLE_ID = "__neutral__"


def role_structure_fingerprint(catalog: RoleCatalog) -> str:
    payload = {
        "representation_id": catalog.representation_id,
        "labels": catalog.component_labels,
        "roles": [
            (role.role_id, role.component_indices, role.device_count)
            for role in catalog.roles
        ],
        "neutral": catalog.neutral.device_count,
    }
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


@dataclass(frozen=True)
class ComponentRoleDeployment:
    """One stable role label for every physical SSD."""

    structure_fingerprint: str
    role_by_ssd: Mapping[int, str]
    retained_live_pages: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_by_ssd", dict(self.role_by_ssd))


def deploy_component_roles(
    *,
    state: ClusterState,
    catalog: RoleCatalog,
    segment_ids: tuple[str, ...],
    profiles: np.ndarray,
    live_pages_by_segment: Mapping[str, int],
    previous: ComponentRoleDeployment | None = None,
) -> ComponentRoleDeployment:
    """Expand integer role quotas and maximize compatible live kept in place."""

    ssd_ids = tuple(sorted(state.ssd_ids))
    fingerprint = role_structure_fingerprint(catalog)
    if (
        previous is not None
        and previous.structure_fingerprint == fingerprint
        and set(previous.role_by_ssd) == set(ssd_ids)
    ):
        return previous
    slots = tuple(
        role.role_id
        for role in catalog.roles
        for _ in range(role.device_count)
    ) + (NEUTRAL_ROLE_ID,) * catalog.neutral.device_count
    if len(slots) != len(ssd_ids):
        raise ValueError("component role quotas do not cover every SSD")
    if set(segment_ids) != set(state.assignments):
        raise ValueError("component deployment requires the complete resident population")
    if set(live_pages_by_segment) != set(state.assignments):
        raise ValueError("component deployment requires exact live pages for every Segment")

    assessment = ComponentRoleGenerator(catalog.config).assess(profiles, catalog)
    row_by_id = {segment_id: row for row, segment_id in enumerate(segment_ids)}
    role_column = {role_id: index for index, role_id in enumerate(assessment.role_ids)}
    retained = np.zeros((len(ssd_ids), len(slots)), dtype=np.int64)
    ssd_column = {ssd_id: index for index, ssd_id in enumerate(ssd_ids)}
    for segment_id, ssd_id in state.assignments.items():
        row = row_by_id[segment_id]
        pages = int(live_pages_by_segment[segment_id])
        for slot, role_id in enumerate(slots):
            if role_id != NEUTRAL_ROLE_ID and assessment.compatible[
                row, role_column[role_id]
            ]:
                retained[ssd_column[ssd_id], slot] += pages

    # Live retention is primary.  A unit tie bonus preserves an old role label
    # only when the retained-page objective is exactly equal.
    scale = len(ssd_ids) + 1
    weights = (retained * scale).astype(object)
    if previous is not None and set(previous.role_by_ssd) == set(ssd_ids):
        for row, ssd_id in enumerate(ssd_ids):
            for column, role_id in enumerate(slots):
                if previous.role_by_ssd[ssd_id] == role_id:
                    weights[row, column] += 1
    assignment = maximum_weight_assignment(weights.tolist())
    role_by_ssd = {
        ssd_id: slots[assignment[row]] for row, ssd_id in enumerate(ssd_ids)
    }
    retained_total = sum(
        int(retained[row, assignment[row]]) for row in range(len(ssd_ids))
    )
    return ComponentRoleDeployment(
        structure_fingerprint=fingerprint,
        role_by_ssd=role_by_ssd,
        retained_live_pages=retained_total,
    )


__all__ = [
    "ComponentRoleDeployment",
    "NEUTRAL_ROLE_ID",
    "deploy_component_roles",
    "role_structure_fingerprint",
]
