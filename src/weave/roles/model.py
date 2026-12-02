"""Representation-independent contracts for online SSD role generation."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np


def _readonly_array(value, *, dtype, dimensions: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=dtype).copy()
    if array.ndim != dimensions:
        raise ValueError(f"{name} must be {dimensions}-dimensional")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class RoleGenerationConfig:
    """Versioned policy constants; none is inferred from the input result."""

    significant_mass: float = 0.05
    max_dictionary_components: int = 5
    minimum_candidate_device_demand: float = 0.5
    redundancy_coverage: float = 0.70
    minimum_compatibility: float = 0.50
    minimum_core_quality: float = 0.70
    write_tolerance: float = 0.02
    live_tolerance: float = 0.01
    enabled_role_penalty: float = 1e-7
    time_limit_seconds: float = 120.0
    relative_mip_gap: float = 1e-9

    def __post_init__(self) -> None:
        for name in (
            "significant_mass",
            "redundancy_coverage",
            "minimum_compatibility",
            "minimum_core_quality",
        ):
            value = float(getattr(self, name))
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        if self.max_dictionary_components <= 0:
            raise ValueError("max_dictionary_components must be positive")
        if self.minimum_candidate_device_demand <= 0.0:
            raise ValueError("minimum_candidate_device_demand must be positive")
        for name in ("write_tolerance", "live_tolerance"):
            value = float(getattr(self, name))
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.enabled_role_penalty < 0.0:
            raise ValueError("enabled_role_penalty must be nonnegative")
        if not math.isfinite(self.time_limit_seconds) or self.time_limit_seconds <= 0:
            raise ValueError("time_limit_seconds must be finite and positive")
        if not math.isfinite(self.relative_mip_gap) or self.relative_mip_gap < 0:
            raise ValueError("relative_mip_gap must be finite and nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class RoleGenerationRequest:
    """One complete resident-population snapshot at a causal decision boundary."""

    snapshot_id: str
    representation_id: str
    component_labels: tuple[str, ...]
    segment_ids: tuple[str, ...]
    profiles: np.ndarray
    host_write_pages: np.ndarray
    live_pages: np.ndarray
    mature: np.ndarray
    device_count: int
    profile_window_pages: np.ndarray | None = None
    volume_ids: tuple[str, ...] | None = None
    decision_timestamp_us: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        profiles = _readonly_array(
            self.profiles, dtype=np.float64, dimensions=2, name="profiles"
        )
        host = _readonly_array(
            self.host_write_pages,
            dtype=np.int64,
            dimensions=1,
            name="host_write_pages",
        )
        live = _readonly_array(
            self.live_pages, dtype=np.int64, dimensions=1, name="live_pages"
        )
        mature = _readonly_array(
            self.mature, dtype=np.bool_, dimensions=1, name="mature"
        )
        profile_window = (
            host
            if self.profile_window_pages is None
            else _readonly_array(
                self.profile_window_pages,
                dtype=np.int64,
                dimensions=1,
                name="profile_window_pages",
            )
        )
        count, dimensions = profiles.shape
        if count != len(self.segment_ids):
            raise ValueError("segment_ids and profile rows differ")
        if (
            host.shape != (count,)
            or live.shape != (count,)
            or mature.shape != (count,)
            or profile_window.shape != (count,)
        ):
            raise ValueError("role request arrays have different resident populations")
        if len(set(self.segment_ids)) != count:
            raise ValueError("segment_ids must be unique")
        if self.volume_ids is not None and len(self.volume_ids) != count:
            raise ValueError("volume_ids and segment_ids differ")
        if dimensions < 1 or dimensions > 16:
            raise ValueError("component profiles must have 1--16 dimensions")
        if len(self.component_labels) != dimensions:
            raise ValueError("component_labels do not describe every profile column")
        if not self.snapshot_id or not self.representation_id:
            raise ValueError("snapshot_id and representation_id are required")
        if type(self.device_count) is not int or self.device_count <= 0:
            raise ValueError("device_count must be a positive integer")
        if self.decision_timestamp_us is not None and (
            type(self.decision_timestamp_us) is not int
            or self.decision_timestamp_us < 0
        ):
            raise ValueError("decision_timestamp_us must be nonnegative")
        if np.any(~np.isfinite(profiles)) or np.any(profiles < 0.0):
            raise ValueError("profiles must be finite and nonnegative")
        if np.any(host < 0) or np.any(live < 0) or np.any(profile_window < 0):
            raise ValueError("resource pages must be nonnegative integers")
        mass = profiles.sum(axis=1)
        known = mass > 0.0
        if np.any(np.abs(mass[known] - 1.0) > 1e-8):
            raise ValueError("known profile rows must retain complete unit mass")
        if not np.any(host > 0):
            raise ValueError("role generation requires positive cluster host writes")
        if not np.any(profile_window > 0):
            raise ValueError("role generation requires positive profile-window writes")
        if not np.any(live > 0):
            raise ValueError("role generation requires positive cluster live pages")
        object.__setattr__(self, "profiles", profiles)
        object.__setattr__(self, "host_write_pages", host)
        object.__setattr__(self, "live_pages", live)
        object.__setattr__(self, "mature", mature)
        object.__setattr__(self, "profile_window_pages", profile_window)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def known_profile(self) -> np.ndarray:
        known = self.profiles.sum(axis=1) > 0.0
        known.setflags(write=False)
        return known


@dataclass(frozen=True)
class BehaviorAtom:
    atom_id: str
    signature_mask: int | None
    component_indices: tuple[int, ...]
    member_count: int
    host_write_pages: int
    live_pages: int
    host_write_share: float
    live_share: float
    curve: tuple[float, ...]
    category: str


@dataclass(frozen=True)
class RoleCandidate:
    candidate_index: int
    signature_mask: int
    component_indices: tuple[int, ...]
    seed_atom_index: int
    native_host_write_share: float
    native_live_share: float
    seed_curve: tuple[float, ...]


@dataclass(frozen=True)
class RoleDefinition:
    role_id: str
    display_id: str
    candidate_index: int
    signature_mask: int
    component_indices: tuple[int, ...]
    device_count: int
    host_write_share: float
    live_share: float
    core_quality: float
    seed_curve: tuple[float, ...]
    realized_curve: tuple[float, ...]


@dataclass(frozen=True)
class NeutralDemand:
    device_count: int
    host_write_share: float
    live_share: float
    realized_curve: tuple[float, ...]


@dataclass(frozen=True)
class RoleCatalog:
    schema: str
    backend: str
    status: str
    snapshot_id: str
    representation_id: str
    component_labels: tuple[str, ...]
    device_count: int
    config: RoleGenerationConfig
    atoms: tuple[BehaviorAtom, ...]
    candidates: tuple[RoleCandidate, ...]
    roles: tuple[RoleDefinition, ...]
    neutral: NeutralDemand
    candidate_device_counts: tuple[int, ...]
    type_allocations: tuple[tuple[float, ...], ...]
    objective: float
    solver: Mapping[str, Any]
    verification: Mapping[str, Any]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_type_supply: bool = False) -> dict[str, Any]:
        result = {
            "schema": self.schema,
            "backend": self.backend,
            "status": self.status,
            "snapshot_id": self.snapshot_id,
            "representation_id": self.representation_id,
            "component_labels": list(self.component_labels),
            "device_count": self.device_count,
            "config": self.config.to_dict(),
            "funnel": {
                "atom_count": len(self.atoms),
                "candidate_count": len(self.candidates),
                "enabled_role_count": len(self.roles),
            },
            "roles": [dict(item.__dict__) for item in self.roles],
            "neutral": dict(self.neutral.__dict__),
            "candidate_device_counts": list(self.candidate_device_counts),
            "objective": self.objective,
            "solver": dict(self.solver),
            "verification": dict(self.verification),
            "diagnostics": dict(self.diagnostics),
        }
        if include_type_supply:
            result["atoms"] = [dict(item.__dict__) for item in self.atoms]
            result["candidates"] = [dict(item.__dict__) for item in self.candidates]
            result["type_allocations"] = [list(row) for row in self.type_allocations]
        return result


@dataclass(frozen=True)
class RoleAffinityAssessment:
    role_ids: tuple[str, ...]
    coverage: np.ndarray
    compatible: np.ndarray
    structural_contribution: np.ndarray

    def __post_init__(self) -> None:
        coverage = _readonly_array(
            self.coverage, dtype=np.float64, dimensions=2, name="coverage"
        )
        compatible = _readonly_array(
            self.compatible, dtype=np.bool_, dimensions=2, name="compatible"
        )
        contribution = _readonly_array(
            self.structural_contribution,
            dtype=np.float64,
            dimensions=2,
            name="structural_contribution",
        )
        if coverage.shape != compatible.shape or coverage.shape != contribution.shape:
            raise ValueError("role affinity matrices differ")
        if coverage.shape[1] != len(self.role_ids):
            raise ValueError("role affinity columns differ from role_ids")
        object.__setattr__(self, "coverage", coverage)
        object.__setattr__(self, "compatible", compatible)
        object.__setattr__(self, "structural_contribution", contribution)


__all__ = [
    "BehaviorAtom",
    "NeutralDemand",
    "RoleAffinityAssessment",
    "RoleCandidate",
    "RoleCatalog",
    "RoleDefinition",
    "RoleGenerationConfig",
    "RoleGenerationRequest",
]
