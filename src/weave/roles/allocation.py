"""Type-level component-role supply and integer device allocation."""
from __future__ import annotations

import math
import time

import numpy as np

from weave.cluster.policies.migration.optimization_backend import Bounds, LinearConstraint, coo_array, milp, solver_runtime_identity
from weave.roles.base import RoleGenerationError
from weave.roles.components import affinity_matrix
from weave.roles.model import BehaviorAtom, NeutralDemand, RoleCandidate, RoleCatalog, RoleDefinition, RoleGenerationConfig, RoleGenerationRequest
from weave.roles.validation import validate_role_solution


def _matrix(rows: list[dict[int, float]], columns: int):
    rr, cc, values = [], [], []
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            if value:
                rr.append(row_index)
                cc.append(column)
                values.append(value)
    matrix = coo_array(
        (values, (rr, cc)), shape=(len(rows), columns)
    ).tocsr()
    # Older bundled HiGHS wrappers require C-int sparse indices even when
    # scipy.sparse selected platform-long indices for a coo_array.
    matrix.indices = matrix.indices.astype(np.int32, copy=False)
    matrix.indptr = matrix.indptr.astype(np.int32, copy=False)
    return matrix


def _weighted_curve(
    atoms: tuple[BehaviorAtom, ...],
    fractions: np.ndarray,
    assigned_host: float,
) -> tuple[float, ...]:
    if assigned_host <= 0.0:
        return tuple(0.0 for _ in atoms[0].curve)
    result = np.zeros(len(atoms[0].curve), dtype=np.float64)
    for atom, fraction in zip(atoms, fractions):
        result += atom.host_write_share * fraction * np.asarray(atom.curve)
    return tuple(float(value) for value in result / assigned_host)


def _all_neutral_catalog(
    *,
    request: RoleGenerationRequest,
    config: RoleGenerationConfig,
    atoms: tuple[BehaviorAtom, ...],
    candidates: tuple[RoleCandidate, ...],
    diagnostics: dict,
) -> RoleCatalog:
    allocations = np.zeros((len(atoms), len(candidates) + 1), dtype=np.float64)
    allocations[:, -1] = 1.0
    quotas = np.zeros(len(candidates) + 1, dtype=np.int64)
    quotas[-1] = request.device_count
    enabled = np.zeros(len(candidates), dtype=np.int64)
    verification = validate_role_solution(
        request=request,
        config=config,
        atoms=atoms,
        candidates=candidates,
        allocations=allocations,
        device_counts=quotas,
        enabled=enabled,
        reported_objective=0.0,
    )
    host = np.asarray([atom.host_write_share for atom in atoms])
    live = np.asarray([atom.live_share for atom in atoms])
    return RoleCatalog(
        schema="wasp-component-role-catalog-v1",
        backend="component_roles",
        status="no_specialized_supply",
        snapshot_id=request.snapshot_id,
        representation_id=request.representation_id,
        component_labels=request.component_labels,
        device_count=request.device_count,
        config=config,
        atoms=atoms,
        candidates=candidates,
        roles=(),
        neutral=NeutralDemand(
            device_count=request.device_count,
            host_write_share=float(host.sum()),
            live_share=float(live.sum()),
            realized_curve=_weighted_curve(atoms, allocations[:, -1], float(host.sum())),
        ),
        candidate_device_counts=tuple(0 for _ in candidates),
        type_allocations=tuple(tuple(float(v) for v in row) for row in allocations),
        objective=0.0,
        solver={"status": "not_needed", **solver_runtime_identity()},
        verification=verification,
        diagnostics=diagnostics,
    )


def allocate_role_supply(
    *,
    request: RoleGenerationRequest,
    config: RoleGenerationConfig,
    atoms: tuple[BehaviorAtom, ...],
    candidates: tuple[RoleCandidate, ...],
    diagnostics: dict,
) -> RoleCatalog:
    """Solve the frozen type-level model and publish only a verified catalog."""
    if not candidates:
        return _all_neutral_catalog(
            request=request,
            config=config,
            atoms=atoms,
            candidates=candidates,
            diagnostics=diagnostics,
        )
    started = time.perf_counter()
    type_count = len(atoms)
    role_count = len(candidates)
    destination_count = role_count + 1
    allocation_variables = type_count * destination_count
    quota_start = allocation_variables
    enable_start = quota_start + destination_count
    variable_count = enable_start + role_count

    allocation_index = lambda atom, role: atom * destination_count + role
    quota_index = lambda role: quota_start + role
    enable_index = lambda role: enable_start + role

    host = np.asarray([atom.host_write_share for atom in atoms])
    live = np.asarray([atom.live_share for atom in atoms])
    affinity = affinity_matrix(atoms, candidates)
    objective = np.zeros(variable_count, dtype=np.float64)
    lower = np.zeros(variable_count, dtype=np.float64)
    upper = np.ones(variable_count, dtype=np.float64)
    integrality = np.zeros(variable_count, dtype=np.uint8)
    upper[quota_start : quota_start + destination_count] = request.device_count
    integrality[quota_start : quota_start + destination_count] = 1
    integrality[enable_start:] = 1
    for atom_index, atom in enumerate(atoms):
        for role_index in range(role_count):
            objective[allocation_index(atom_index, role_index)] = -host[
                atom_index
            ] * max(
                affinity[atom_index, role_index] - config.minimum_compatibility,
                0.0,
            )
            if (
                atom.signature_mask is None
                or affinity[atom_index, role_index]
                < config.minimum_compatibility - 1e-12
            ):
                upper[allocation_index(atom_index, role_index)] = 0.0
    objective[enable_start:] = config.enabled_role_penalty

    rows: list[dict[int, float]] = []
    row_lower: list[float] = []
    row_upper: list[float] = []

    def constraint(terms, minimum=-math.inf, maximum=math.inf):
        rows.append(terms)
        row_lower.append(minimum)
        row_upper.append(maximum)

    for atom_index in range(type_count):
        constraint(
            {
                allocation_index(atom_index, role): 1.0
                for role in range(destination_count)
            },
            1.0,
            1.0,
        )
    constraint(
        {quota_index(role): 1.0 for role in range(destination_count)},
        request.device_count,
        request.device_count,
    )
    for role_index, candidate in enumerate(candidates):
        constraint(
            {
                quota_index(role_index): 1.0,
                enable_index(role_index): -request.device_count,
            },
            maximum=0.0,
        )
        constraint(
            {
                quota_index(role_index): 1.0,
                enable_index(role_index): -1.0,
            },
            minimum=0.0,
        )
        constraint(
            {
                allocation_index(candidate.seed_atom_index, role_index): 1.0,
                enable_index(role_index): -1.0,
            },
            0.0,
            0.0,
        )
        constraint(
            {
                allocation_index(atom_index, role_index): host[atom_index]
                * (affinity[atom_index, role_index] - config.minimum_core_quality)
                for atom_index in range(type_count)
            },
            minimum=0.0,
        )
    for destination in range(destination_count):
        for resource, tolerance in (
            (host, config.write_tolerance),
            (live, config.live_tolerance),
        ):
            constraint(
                {
                    **{
                        allocation_index(atom_index, destination): resource[atom_index]
                        for atom_index in range(type_count)
                    },
                    quota_index(destination): -(1.0 - tolerance)
                    / request.device_count,
                },
                minimum=0.0,
            )
            constraint(
                {
                    **{
                        allocation_index(atom_index, destination): resource[atom_index]
                        for atom_index in range(type_count)
                    },
                    quota_index(destination): -(1.0 + tolerance)
                    / request.device_count,
                },
                maximum=0.0,
            )

    result = milp(
        objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(
            _matrix(rows, variable_count),
            np.asarray(row_lower),
            np.asarray(row_upper),
        ),
        options={
            "time_limit": config.time_limit_seconds,
            "mip_rel_gap": config.relative_mip_gap,
        },
    )
    elapsed = time.perf_counter() - started
    if result.x is None or result.fun is None:
        raise RoleGenerationError(
            f"component-role allocation produced no feasible incumbent: {result.message}"
        )
    allocations = np.asarray(result.x[:allocation_variables]).reshape(
        type_count, destination_count
    )
    quotas = np.rint(
        result.x[quota_start : quota_start + destination_count]
    ).astype(np.int64)
    enabled = np.rint(result.x[enable_start:]).astype(np.int64)
    verification = validate_role_solution(
        request=request,
        config=config,
        atoms=atoms,
        candidates=candidates,
        allocations=allocations,
        device_counts=quotas,
        enabled=enabled,
        reported_objective=float(result.fun),
    )
    roles: list[RoleDefinition] = []
    for candidate_index, candidate in enumerate(candidates):
        if not enabled[candidate_index]:
            continue
        assigned_host = float(np.dot(host, allocations[:, candidate_index]))
        assigned_live = float(np.dot(live, allocations[:, candidate_index]))
        core = float(
            np.dot(
                host * affinity[:, candidate_index],
                allocations[:, candidate_index],
            )
            / assigned_host
        )
        roles.append(
            RoleDefinition(
                role_id=(
                    f"component/{request.representation_id}/"
                    f"mask-{candidate.signature_mask:x}"
                ),
                display_id=f"R{len(roles)}",
                candidate_index=candidate_index,
                signature_mask=candidate.signature_mask,
                component_indices=candidate.component_indices,
                device_count=int(quotas[candidate_index]),
                host_write_share=assigned_host,
                live_share=assigned_live,
                core_quality=core,
                seed_curve=candidate.seed_curve,
                realized_curve=_weighted_curve(
                    atoms, allocations[:, candidate_index], assigned_host
                ),
            )
        )
    neutral_index = role_count
    neutral_host = float(np.dot(host, allocations[:, neutral_index]))
    neutral_live = float(np.dot(live, allocations[:, neutral_index]))
    solver_status = "optimal" if result.status == 0 else "feasible_incumbent"
    gap = getattr(result, "mip_gap", None)
    gap = None if gap is None or not math.isfinite(float(gap)) else float(gap)
    return RoleCatalog(
        schema="wasp-component-role-catalog-v1",
        backend="component_roles",
        status=solver_status,
        snapshot_id=request.snapshot_id,
        representation_id=request.representation_id,
        component_labels=request.component_labels,
        device_count=request.device_count,
        config=config,
        atoms=atoms,
        candidates=candidates,
        roles=tuple(roles),
        neutral=NeutralDemand(
            device_count=int(quotas[neutral_index]),
            host_write_share=neutral_host,
            live_share=neutral_live,
            realized_curve=_weighted_curve(
                atoms, allocations[:, neutral_index], neutral_host
            ),
        ),
        candidate_device_counts=tuple(int(value) for value in quotas[:-1]),
        type_allocations=tuple(
            tuple(float(value) for value in row) for row in allocations
        ),
        objective=float(result.fun),
        solver={
            **solver_runtime_identity(),
            "status": solver_status,
            "message": str(result.message),
            "status_code": int(result.status),
            "gap": gap,
            "dual_bound": (
                float(result.mip_dual_bound)
                if getattr(result, "mip_dual_bound", None) is not None
                and math.isfinite(float(result.mip_dual_bound))
                else None
            ),
            "seconds": elapsed,
        },
        verification=verification,
        diagnostics={
            **diagnostics,
            "model": {
                "continuous_allocation_variables": allocation_variables,
                "integer_device_variables": destination_count,
                "binary_enable_variables": role_count,
                "total_variables": variable_count,
                "constraint_rows": len(rows),
            },
        },
    )


__all__ = ["allocate_role_supply"]
