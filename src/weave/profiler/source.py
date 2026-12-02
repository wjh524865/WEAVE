"""Replaceable profile-source contract for causal cluster replay."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np

from weave.features.profile import SegmentProfile
from weave.features.retention import RetentionObservation

if TYPE_CHECKING:
    from weave.roles import RoleGenerationRequest


@dataclass(frozen=True)
class RetentionBatch:
    """One due birth batch, never the latest nonempty batch per Segment."""

    batch_id: int
    birth_start_us: int
    birth_end_us: int
    available_at_us: int
    observations: Mapping[str, RetentionObservation]
    partial_request_counts: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SegmentProfileEvidence:
    """Maturity evidence for one explicit half-open profile window."""

    segment_id: str
    window_start_timestamp_us: int
    window_end_timestamp_us: int
    horizon_seconds: int
    window_write_blocks: int
    completed_intervals: int | None
    pending_intervals: int | None
    confidence: float | None
    observed_seconds: float
    eligible: bool
    reason: str
    representation_id: str | None = None
    request_count: int | None = None
    available_at_us: int | None = None


def _decision_array(value, *, dtype, dimensions: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=dtype).copy()
    if result.ndim != dimensions:
        raise ValueError(f"{name} must be {dimensions}-dimensional")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ComponentDecisionSnapshot:
    """Frozen per-Segment component facts consumed by one migration decision."""

    snapshot_id: str
    representation_id: str
    component_labels: tuple[str, ...]
    segment_ids: tuple[str, ...]
    volume_ids: tuple[str, ...]
    profiles: np.ndarray
    host_write_pages: np.ndarray
    available: np.ndarray
    certified: np.ndarray
    shared_mass: np.ndarray
    profile_window_slots: tuple[int, int]
    resource_window_slots: tuple[int, int]

    def __post_init__(self) -> None:
        profiles = _decision_array(
            self.profiles, dtype=np.float64, dimensions=2, name="profiles"
        )
        host = _decision_array(
            self.host_write_pages,
            dtype=np.int64,
            dimensions=1,
            name="host_write_pages",
        )
        available = _decision_array(
            self.available, dtype=np.bool_, dimensions=1, name="available"
        )
        certified = _decision_array(
            self.certified, dtype=np.bool_, dimensions=1, name="certified"
        )
        shared = _decision_array(
            self.shared_mass, dtype=np.float64, dimensions=1, name="shared_mass"
        )
        count, dimensions = profiles.shape
        if (
            len(self.segment_ids) != count
            or len(self.volume_ids) != count
            or host.shape != (count,)
            or available.shape != (count,)
            or certified.shape != (count,)
            or shared.shape != (count,)
        ):
            raise ValueError("component decision arrays describe different populations")
        if len(set(self.segment_ids)) != count:
            raise ValueError("component decision Segment ids must be unique")
        if len(self.component_labels) != dimensions:
            raise ValueError("component decision labels do not match profiles")
        if np.any(host < 0) or np.any(~np.isfinite(profiles)) or np.any(profiles < 0):
            raise ValueError("component decision facts are invalid")
        if np.any(certified & ~available):
            raise ValueError("a certified component profile must be available")
        object.__setattr__(self, "profiles", profiles)
        object.__setattr__(self, "host_write_pages", host)
        object.__setattr__(self, "available", available)
        object.__setattr__(self, "certified", certified)
        object.__setattr__(self, "shared_mass", shared)


@dataclass(frozen=True)
class ProfileSnapshot:
    """Profiles visible at one control-plane decision timestamp."""

    decision_timestamp_us: int
    horizon_seconds: int
    profiles: Mapping[str, SegmentProfile]
    evidence: Mapping[str, SegmentProfileEvidence]
    retention_batch: RetentionBatch | None = None
    role_generation_request: "RoleGenerationRequest | None" = None
    component_decision: ComponentDecisionSnapshot | None = None


class SegmentProfileSource(ABC):
    """Supply fixed-horizon profiles without changing host replay semantics."""

    name: str
    observes_host_writes: bool = True
    decision_coordinate: str = "wall_clock"
    supplies_profiles: bool = True

    @abstractmethod
    def observe(
        self,
        *,
        segment_id: str,
        timestamp_us: int,
        lba_4k: int,
        length_4k: int,
    ) -> None:
        """Observe one routed host write when this source needs replay input."""

    @abstractmethod
    def snapshot(self, decision_timestamp_us: int) -> ProfileSnapshot:
        """Return only profile evidence available no later than the decision."""

    def diagnostics(self) -> Mapping[str, Any]:
        return {"profile_source": self.name}

    def next_decision_timestamp_us(
        self, after_timestamp_us: int
    ) -> int | None:
        """Return the next source-owned barrier, or None for wall-clock epochs."""

        return None


__all__ = [
    "ProfileSnapshot",
    "ComponentDecisionSnapshot",
    "SegmentProfileEvidence",
    "SegmentProfileSource",
]
