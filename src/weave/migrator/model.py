"""Frozen role-realization facts and independent whole-layout acceptance."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from weave.cluster.policies.migration.placement_resources import integer_balance_bounds


@dataclass(frozen=True)
class ComponentMigrationConfig:
    capacity_tolerance: float = .01
    write_tolerance: float = .20
    copy_peak_fraction: float = .90
    solver_time_limit_seconds: float = 60.0
    reference_time_limit_seconds: float = 300.0
    reference_lp_time_limit_seconds: float = 60.0
    reference_relative_gap: float = .005
    affinity_retention: float = .95
    subset_time_limit_seconds: float = 60.0
    subset_relative_mip_gap: float = .01
    path_time_limit_seconds: float = 30.0
    minimum_domain_spread: float = .995

    def __post_init__(self):
        for name in ("capacity_tolerance", "write_tolerance", "reference_relative_gap", "subset_relative_mip_gap"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        for name in ("copy_peak_fraction", "affinity_retention"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be finite and in (0, 1]")
        if not np.isfinite(self.minimum_domain_spread) or not 0 <= self.minimum_domain_spread <= 1:
            raise ValueError("minimum_domain_spread must be finite and in [0, 1]")
        for name in ("solver_time_limit_seconds", "reference_time_limit_seconds", "reference_lp_time_limit_seconds",
                     "subset_time_limit_seconds", "path_time_limit_seconds"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")


class PlanningTimeExpired(RuntimeError):
    pass


def solver_time_left(limit: float, deadline: float | None) -> float:
    remaining = limit if deadline is None else min(limit, deadline - perf_counter())
    if remaining <= 0:
        raise PlanningTimeExpired("role planning work budget exhausted")
    return max(.001, remaining)


@dataclass
class ComponentPlacementProblem:
    segment_ids: tuple[str, ...]
    volume_ids: tuple[str, ...]
    ssd_ids: tuple[int, ...]
    origin: np.ndarray
    host: np.ndarray
    live: np.ndarray
    profiles: np.ndarray
    coverage: np.ndarray
    role_masks: tuple[np.ndarray, ...]
    role_columns: np.ndarray
    movable: np.ndarray
    certified: np.ndarray
    planned: np.ndarray
    execution: np.ndarray
    minimum_compatibility: float
    core_floor: float
    pool_write_tolerance: float
    pool_live_tolerance: float
    config: ComponentMigrationConfig
    neutral_affinity: float = 0.5

    def __post_init__(self):
        if not np.isfinite(self.neutral_affinity) or not 0 <= self.neutral_affinity <= 1:
            raise ValueError('neutral affinity must be finite and in [0, 1]')
        n, disks, roles = len(self.segment_ids), len(self.ssd_ids), self.coverage.shape[1]
        if (len(set(self.segment_ids)) != n or len(self.volume_ids) != n
                or len(set(self.ssd_ids)) != disks or not disks
                or self.origin.shape != (n,) or self.host.shape != (n,)
                or self.live.shape != (n,) or self.movable.shape != (n,)
                or self.certified.shape != (n,) or self.coverage.shape[0] != n
                or self.profiles.shape[0] != n or self.role_columns.shape != (disks,)
                or len(self.role_masks) != roles
                or any(mask.shape != (self.profiles.shape[1],) for mask in self.role_masks)
                or self.planned.shape != (disks,) or self.execution.shape != (disks,)):
            raise ValueError("component placement facts have inconsistent populations")
        if (np.any(self.origin < 0) or np.any(self.origin >= disks)
                or np.any(self.role_columns < -1) or np.any(self.role_columns >= roles)
                or np.any(self.host < 0) or np.any(self.live < 0)
                or np.any(self.planned <= 0) or np.any(self.planned > self.execution)
                or np.any(~np.isfinite(self.profiles)) or np.any(~np.isfinite(self.coverage))
                or np.any(self.coverage < 0) or np.any(self.coverage > 1 + 1e-8)):
            raise ValueError("component placement contains invalid resources or profiles")
        self.pools = self.role_columns.copy()
        self.pools[self.pools < 0] = roles
        self.pool_sizes = np.bincount(self.pools, minlength=roles + 1)
        # Admission still uses coverage. Neutral's accounting value must not
        # become an additional component dictionary or change eligibility.
        self.scoring_coverage = np.column_stack((self.coverage, np.full(n,self.neutral_affinity)))
        _, self.volume_codes = np.unique(self.volume_ids, return_inverse=True)
        self.h_limits = integer_balance_bounds(self.host, disks, self.config.write_tolerance)
        self.v_limits = integer_balance_bounds(self.live, disks, self.config.capacity_tolerance)

    @property
    def disk_count(self):
        return len(self.ssd_ids)

    @property
    def role_count(self):
        return self.coverage.shape[1]

    @property
    def neutral_score_baseline_pages(self):
        return self.neutral_affinity * float(self.host.sum())

    def resource_bands(self):
        hlow = np.full(self.disk_count, self.h_limits[0], dtype=float)
        hhigh = np.full(self.disk_count, self.h_limits[1], dtype=float)
        vlow = np.full(self.disk_count, self.v_limits[0], dtype=float)
        vhigh = np.minimum(self.v_limits[1], self.planned).astype(float)
        return hlow, hhigh, vlow, vhigh

    def pool_bands(self):
        quota = self.pool_sizes / self.disk_count
        desired_h, desired_v = quota * self.host.sum(), quota * self.live.sum()
        return (desired_h * (1 - self.pool_write_tolerance),
                desired_h * (1 + self.pool_write_tolerance),
                desired_v * (1 - self.pool_live_tolerance),
                desired_v * (1 + self.pool_live_tolerance))

    def spread(self, mapping):
        pools = self.pools[mapping]
        code = self.volume_codes.astype(np.int64) * len(self.pool_sizes) + pools
        unique, sizes = np.unique(code, return_counts=True)
        maximum = int(np.minimum(sizes, self.pool_sizes[unique % len(self.pool_sizes)]).sum())
        actual = len(np.unique(code * self.disk_count + mapping))
        return actual / maximum if maximum else 1.0

    def metrics(self, mapping):
        if mapping.shape != self.origin.shape or np.any(mapping < 0) or np.any(mapping >= self.disk_count):
            raise ValueError("component target has invalid SSD indexes")
        h = np.bincount(mapping, weights=self.host, minlength=self.disk_count)
        v = np.bincount(mapping, weights=self.live, minlength=self.disk_count)
        margins = np.zeros(self.disk_count)
        core = np.zeros(self.disk_count)
        formed = []
        for role in range(self.role_count):
            disks = np.flatnonzero(self.role_columns == role)
            mass = np.bincount(mapping, weights=self.host * self.coverage[:, role], minlength=self.disk_count)
            margins[disks] = mass[disks] - self.core_floor * h[disks]
            core[disks] = np.divide(mass[disks], h[disks], out=np.zeros(len(disks)), where=h[disks] > 0)
            if len(disks) and np.all(margins[disks] >= -1e-6):
                formed.append(role)
        ph = np.bincount(self.pools, weights=h, minlength=self.role_count + 1)
        pv = np.bincount(self.pools, weights=v, minlength=self.role_count + 1)
        hl, hh, vl, vh = self.resource_bands()
        phl, phh, pvl, pvh = self.pool_bands()
        resource_valid = bool(np.all(h >= hl) and np.all(h <= hh) and np.all(v >= vl) and np.all(v <= vh))
        pool_valid = bool(np.all(ph >= phl - 1e-6) and np.all(ph <= phh + 1e-6)
                          and np.all(pv >= pvl - 1e-6) and np.all(pv <= pvh + 1e-6))
        spread = self.spread(mapping)
        roles = []
        for role in range(self.role_count):
            disks = np.flatnonzero(self.role_columns == role)
            roles.append({"role": role, "device_count": len(disks),
                          "formed_devices": int(np.sum(margins[disks] >= -1e-6)),
                          "minimum_core": float(core[disks].min()) if len(disks) else 0.0,
                          "pool_core": float(np.dot(h[disks], core[disks]) / max(h[disks].sum(), 1))})
        return {"host": h, "live": v, "margins": margins, "core": core,
                "quality_deficit_pages": float(np.maximum(-margins, 0).sum()),
                "formed_roles": tuple(formed), "resource_valid": resource_valid,
                "pool_resource_valid": pool_valid, "domain_spread": spread,
                "service_valid": spread + 1e-12 >= self.config.minimum_domain_spread,
                "roles": roles}

    def validate(self, mapping, required_roles):
        facts = self.metrics(mapping)
        changed = mapping != self.origin
        reasons = []
        if np.any(changed & ~self.movable): reasons.append("fixed_resident_moved")
        incoming = np.flatnonzero(changed & (self.role_columns[mapping] >= 0))
        if len(incoming) and np.any(self.coverage[incoming, self.role_columns[mapping[incoming]]]
                                   < self.minimum_compatibility - 1e-10):
            reasons.append("incompatible_incoming")
        if not facts["resource_valid"]: reasons.append("ssd_resource_bounds")
        if not facts["pool_resource_valid"]: reasons.append("pool_resource_bounds")
        if not set(required_roles).issubset(facts["formed_roles"]): reasons.append("role_core_bounds")
        if not facts["service_valid"]: reasons.append("domain_spreading")
        return not reasons, facts, reasons

    def summary(self, facts):
        h, v = facts["host"], facts["live"]
        return {"resource_valid": facts["resource_valid"],
                "pool_resource_valid": facts["pool_resource_valid"],
                "domain_spread": facts["domain_spread"], "roles": facts["roles"],
                "formed_devices": sum(r["formed_devices"] for r in facts["roles"]),
                "quality_deficit_pages": facts["quality_deficit_pages"],
                "host_range_ratio": [float(h.min() / max(h.mean(), 1)), float(h.max() / max(h.mean(), 1))],
                "live_range_ratio": [float(v.min() / max(v.mean(), 1)), float(v.max() / max(v.mean(), 1))]}


class AffinityPlacementProblem(ComponentPlacementProblem):
    """Current contract: pool bounds follow SSD bounds; no extra pool quotas.

    The base narrow-pool formulation remains only for registered EXP-0030
    construction comparisons. It is not used by the online affinity planner.
    """

    def pool_bands(self):
        return tuple(np.bincount(self.pools, weights=bound,
                                 minlength=self.role_count + 1)
                     for bound in self.resource_bands())

    def summary(self, facts):
        h, v = facts['host'], facts['live']
        roles = []
        for role in facts['roles']:
            cores = facts['core'][self.role_columns == role['role']]
            roles.append({**role, 'formed70': int(np.sum(cores >= .7-1e-9)),
                          'formed80': int(np.sum(cores >= .8-1e-9))})
        return {'resource_valid': facts['resource_valid'],
                'pool_resource_valid': facts['pool_resource_valid'],
                'pool_constraint_mode': 'derived_from_SSD_bounds',
                'domain_spread': facts['domain_spread'], 'roles': roles,
                'formed_devices': sum(r['formed_devices'] for r in roles),
                'score_pages': float(np.dot(h, facts['core']) + self.neutral_affinity*h[self.role_columns<0].sum()),
                'host_range_ratio': [float(h.min()/max(h.mean(), 1)), float(h.max()/max(h.mean(), 1))],
                'live_range_ratio': [float(v.min()/max(v.mean(), 1)), float(v.max()/max(v.mean(), 1))],
                'host_cv': float(h.std()/max(h.mean(), 1)), 'live_cv': float(v.std()/max(v.mean(), 1))}
