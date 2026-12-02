"""Independent arithmetic validation for a component-role demand certificate."""
from __future__ import annotations

import math

import numpy as np

from weave.roles.components import affinity_matrix
from weave.roles.model import BehaviorAtom, RoleCandidate, RoleGenerationConfig, RoleGenerationRequest


def validate_role_solution(
    *,
    request: RoleGenerationRequest,
    config: RoleGenerationConfig,
    atoms: tuple[BehaviorAtom, ...],
    candidates: tuple[RoleCandidate, ...],
    allocations: np.ndarray,
    device_counts: np.ndarray,
    enabled: np.ndarray,
    reported_objective: float,
    tolerance: float = 5e-7,
) -> dict:
    """Recompute conservation, resource bands, compatibility, and core quality."""
    atom_count = len(atoms)
    role_count = len(candidates)
    if allocations.shape != (atom_count, role_count + 1):
        raise ValueError("role allocation matrix has the wrong shape")
    if device_counts.shape != (role_count + 1,) or enabled.shape != (role_count,):
        raise ValueError("role device vectors have the wrong shape")
    if np.any(~np.isfinite(allocations)) or np.any(allocations < -tolerance):
        raise ValueError("role allocation contains invalid fractions")
    if np.any(np.abs(allocations.sum(axis=1) - 1.0) > tolerance):
        raise ValueError("atom supply is not conserved exactly once")
    if np.any(np.abs(device_counts - np.rint(device_counts)) > tolerance):
        raise ValueError("device quotas are not integral")
    quotas = np.rint(device_counts).astype(np.int64)
    if int(quotas.sum()) != request.device_count or np.any(quotas < 0):
        raise ValueError("device quotas do not conserve the cluster")
    affinity = affinity_matrix(atoms, candidates)
    host = np.asarray([atom.host_write_share for atom in atoms])
    live = np.asarray([atom.live_share for atom in atoms])
    role_rows = []
    objective = 0.0
    for role_index, candidate in enumerate(candidates):
        active = bool(enabled[role_index])
        if active != bool(quotas[role_index] > 0):
            raise ValueError("role enable bit and device quota disagree")
        seed = candidate.seed_atom_index
        if abs(allocations[seed, role_index] - float(active)) > tolerance:
            raise ValueError("enabled role does not retain its exact seed atom")
        forbidden = affinity[:, role_index] < config.minimum_compatibility - 1e-12
        forbidden |= np.asarray(
            [atom.signature_mask is None for atom in atoms], dtype=bool
        )
        if np.any(allocations[forbidden, role_index] > tolerance):
            raise ValueError("incompatible or unknown supply entered a role")
        assigned_host = float(np.dot(host, allocations[:, role_index]))
        assigned_live = float(np.dot(live, allocations[:, role_index]))
        target = quotas[role_index] / request.device_count
        host_lower = target * (1.0 - config.write_tolerance)
        host_upper = target * (1.0 + config.write_tolerance)
        live_lower = target * (1.0 - config.live_tolerance)
        live_upper = target * (1.0 + config.live_tolerance)
        if not host_lower - tolerance <= assigned_host <= host_upper + tolerance:
            raise ValueError("role host-write share is outside its multiplicative band")
        if not live_lower - tolerance <= assigned_live <= live_upper + tolerance:
            raise ValueError("role live share is outside its multiplicative band")
        core_numerator = float(
            np.dot(host * affinity[:, role_index], allocations[:, role_index])
        )
        core = core_numerator / assigned_host if assigned_host else 0.0
        if active and core + tolerance < config.minimum_core_quality:
            raise ValueError("enabled role does not retain aggregate core quality")
        objective -= float(
            np.dot(
                host * np.maximum(affinity[:, role_index] - config.minimum_compatibility, 0.0),
                allocations[:, role_index],
            )
        )
        objective += config.enabled_role_penalty * int(active)
        role_rows.append(
            {
                "candidate_index": role_index,
                "signature_mask": candidate.signature_mask,
                "enabled": active,
                "device_count": int(quotas[role_index]),
                "host_write_share": assigned_host,
                "live_share": assigned_live,
                "core_quality": core if active else None,
            }
        )
    neutral = role_count
    neutral_host = float(np.dot(host, allocations[:, neutral]))
    neutral_live = float(np.dot(live, allocations[:, neutral]))
    neutral_target = quotas[neutral] / request.device_count
    if not neutral_target * (1 - config.write_tolerance) - tolerance <= neutral_host <= neutral_target * (1 + config.write_tolerance) + tolerance:
        raise ValueError("neutral host-write share is outside its multiplicative band")
    if not neutral_target * (1 - config.live_tolerance) - tolerance <= neutral_live <= neutral_target * (1 + config.live_tolerance) + tolerance:
        raise ValueError("neutral live share is outside its multiplicative band")
    if not math.isfinite(reported_objective) or abs(objective - reported_objective) > tolerance:
        raise ValueError("reported role objective does not match independent recomputation")
    if abs(sum(row["host_write_share"] for row in role_rows) + neutral_host - 1.0) > tolerance:
        raise ValueError("catalog host-write demand does not close")
    if abs(sum(row["live_share"] for row in role_rows) + neutral_live - 1.0) > tolerance:
        raise ValueError("catalog live demand does not close")
    return {
        "status": "verified",
        "objective": objective,
        "host_write_share_sum": sum(row["host_write_share"] for row in role_rows) + neutral_host,
        "live_share_sum": sum(row["live_share"] for row in role_rows) + neutral_live,
        "device_count_sum": int(quotas.sum()),
        "roles": role_rows,
        "neutral": {
            "device_count": int(quotas[neutral]),
            "host_write_share": neutral_host,
            "live_share": neutral_live,
        },
    }


__all__ = ["validate_role_solution"]
