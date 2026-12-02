"""Finite-age host-version retention facts and fixed log-age curve geometry.

Independent of the legacy UID representation, placement and SSD simulation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping, Sequence

from weave.features.lifecycle import LifecycleFeature, lifecycle_distance

REPRESENTATION = "host_version_retention_log_age_rms_v1"
DEFAULT_AGES_SECONDS = (1, 3, 10, 30, 60, 180, 600, 1800, 3600, 7200,
                       14400, 21600, 28800, 43200, 64800, 86400)


@dataclass(frozen=True)
class RetentionGeometry:
    """Fixed curve coordinates; no fitted UID scaling or observed extrema."""

    ages_seconds: tuple[int, ...] = DEFAULT_AGES_SECONDS

    def __post_init__(self):
        log_age_weights(self.ages_seconds)

    @property
    def weights(self):
        return log_age_weights(self.ages_seconds)

    def to_dict(self):
        return {"representation_id": REPRESENTATION, "ages_seconds": list(self.ages_seconds),
                "weights": list(self.weights), "coordinate": "real_time_age_seconds",
                "distance": "log_age_trapezoidal_rms", "fitted_scaling": False}


def log_age_weights(ages: Sequence[int]) -> tuple[float, ...]:
    """Normalized trapezoidal node weights on log(seconds), not log(S)."""
    if not ages or any(type(a) is not int or a <= 0 for a in ages) or tuple(ages) != tuple(sorted(set(ages))):
        raise ValueError("ages must be positive, unique and increasing")
    if len(ages) == 1:
        return (1.0,)
    x = [math.log(a) for a in ages]
    weights = [(x[1]-x[0])/2]
    weights.extend((x[i+1]-x[i-1])/2 for i in range(1, len(x)-1))
    weights.append((x[-1]-x[-2])/2)
    return tuple(w/(x[-1]-x[0]) for w in weights)


def curve_feature(curve: Sequence[float], weights: Sequence[float]) -> LifecycleFeature:
    if len(curve) != len(weights) or not weights or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("invalid curve weights")
    if not math.isclose(sum(weights), 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("curve weights must sum to one")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in curve):
        raise ValueError("invalid retention fraction")
    if any(a < b for a, b in zip(curve, curve[1:])):
        raise ValueError("retention curve must be non-increasing")
    # Existing distance divides squared norm by dimension. Compensate exactly.
    return LifecycleFeature(tuple(v*math.sqrt(len(weights)*w) for v, w in zip(curve, weights)))


def prototype_curve(feature: LifecycleFeature, weights: Sequence[float]) -> tuple[float, ...]:
    return tuple(v/math.sqrt(len(weights)*w) for v, w in zip(feature.values, weights))


@dataclass(frozen=True)
class CurveAssignment:
    group: str | None
    nearest: float
    second: float | None
    margin: float | None
    ambiguous: bool


def assign_curve(feature: LifecycleFeature, prototypes: Mapping[str, LifecycleFeature]) -> CurveAssignment:
    if not prototypes:
        raise ValueError("no frozen prototypes")
    ranked = sorted((lifecycle_distance(feature, p), group) for group, p in prototypes.items())
    nearest, group = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else None
    margin = None if second is None else second-nearest
    # Exact numerical ties only: no empirical radius or near-boundary rejection.
    ambiguous = second is not None and nearest == second
    return CurveAssignment(None if ambiguous else group, nearest, second, margin, ambiguous)


@dataclass(frozen=True)
class RetentionObservation:
    segment_id: str
    ordinal: int
    batch_id: int
    birth_start_us: int
    birth_end_us: int
    as_of_us: int
    available_at_us: int
    request_count: int
    versions: int
    first_write_us: int
    full_followup: bool
    failed: tuple[int, ...]
    retained: tuple[int, ...]
    unknown: tuple[int, ...]

    def validate(self, dimensions: int, horizon_us: int, max_age_us: int) -> None:
        if self.birth_end_us-self.birth_start_us != horizon_us or self.available_at_us != self.birth_end_us+max_age_us:
            raise ValueError("retention batch/availability identity mismatch")
        if not self.birth_start_us <= self.first_write_us < min(self.birth_end_us, self.as_of_us):
            raise ValueError("noncausal first-write timestamp")
        if self.versions <= 0 or not 0 < self.request_count <= self.versions:
            raise ValueError("invalid retention support")
        if not all(len(v) == dimensions for v in (self.failed, self.retained, self.unknown)):
            raise ValueError("retention dimension mismatch")
        for f, r, u in zip(self.failed, self.retained, self.unknown):
            if min(f, r, u) < 0 or f+r+u != self.versions:
                raise ValueError("retention count conservation failed")
        if any(a > b for a, b in zip(self.failed, self.failed[1:])) or any(a < b for a, b in zip(self.retained, self.retained[1:])):
            raise ValueError("retention counts violate age monotonicity")
        if self.full_followup != (self.as_of_us >= self.available_at_us) or (self.full_followup and any(self.unknown)):
            raise ValueError("invalid full-followup claim")

    @property
    def lower(self) -> tuple[float, ...]:
        return tuple(r/self.versions for r in self.retained)

    @property
    def upper(self) -> tuple[float, ...]:
        return tuple(1-f/self.versions for f in self.failed)

    @property
    def curve(self) -> tuple[float, ...] | None:
        return self.lower if self.full_followup else None

    def reason(self, min_requests: int) -> str:
        if self.birth_end_us > self.as_of_us:
            return "birth_incomplete"
        if not self.full_followup:
            return "followup_incomplete"
        if self.request_count < min_requests:
            return "insufficient_requests"
        return "eligible"


@dataclass(frozen=True)
class RetentionBinding:
    state: str = "Prior"
    group: str | None = None
    candidate: str | None = None
    streak: int = 0
    last_batch: int = -1
    usable: bool = False
    reason: str = "no_evidence"

    def advance(self, *, batch: int, group: str | None, reason: str,
                required: int, training: bool = False) -> "RetentionBinding":
        """One new due birth batch; missing/ineligible batches are explicit evidence gaps."""
        if required < 1:
            raise ValueError("required consecutive batches must be positive")
        if batch <= self.last_batch:
            return self
        if training:
            return RetentionBinding("Tentative", candidate=group, last_batch=batch,
                                    reason="training_excluded")
        if reason != "eligible" or group is None:
            return RetentionBinding(self.state, self.group, last_batch=batch, reason=reason)
        if self.state == "Bound" and self.group == group:
            return replace(self, last_batch=batch, usable=True, reason="same_group")
        streak = self.streak+1 if batch == self.last_batch+1 and self.candidate == group else 1
        bound = streak >= required
        return RetentionBinding("Bound" if bound else "Tentative",
            group if bound else None, group, streak, batch, bound,
            "bound" if bound else ("group_changed" if self.state == "Bound" else "awaiting_consecutive"))
