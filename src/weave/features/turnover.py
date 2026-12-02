"""Causal closed-window turnover profiles on a shared host-write clock."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


RAW_AGE_SLOTS = 15
RAW_PROFILE_DIMENSIONS = 16
TURNOVER_BAND_LABELS = (
    "0.0-0.1",
    "0.1-0.2",
    "0.2-0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.7",
    "0.7-0.9",
    "0.9-1.2",
    "1.2-1.5",
    ">1.5",
)
TURNOVER_BAND_COMPONENTS = (
    (0,),
    (1,),
    (2,),
    (3,),
    (4,),
    (5, 6),
    (7, 8),
    (9, 10, 11),
    (12, 13, 14),
    (15,),
)


@dataclass(frozen=True)
class ClosedWindowCounts:
    """Per-Segment sufficient statistics visible at one window close."""

    born: np.ndarray
    requests: np.ndarray
    deaths: np.ndarray
    at_risk: np.ndarray
    alive_by_age: np.ndarray


@dataclass(frozen=True)
class ClosedWindowProfile:
    """One causal risk-set estimate and its explicit support metadata."""

    born: np.ndarray
    requests: np.ndarray
    raw_distribution: np.ndarray
    band_distribution: np.ndarray
    age_supported: np.ndarray


@dataclass(frozen=True)
class TurnoverStability:
    """Full-distribution overlap and stability for adjacent closed windows."""

    shared_mass: np.ndarray
    certified: np.ndarray


def certify_adjacent_turnover_windows(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    previous_available: np.ndarray,
    current_available: np.ndarray,
    stability_threshold: float = 0.70,
) -> TurnoverStability:
    """Apply paper §4.2: overlap = sum(min(p_previous, p_current)) = 1 - TV.

    Missing profiles never certify a Segment, including an all-zero pair.
    Available profiles must be probability distributions, not unnormalized counts.
    """
    left = np.asarray(previous, dtype=np.float64)
    right = np.asarray(current, dtype=np.float64)
    left_available = np.asarray(previous_available, dtype=np.bool_)
    right_available = np.asarray(current_available, dtype=np.bool_)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("adjacent turnover distributions must have one common shape")
    if left_available.shape != (len(left),) or right_available.shape != (len(left),):
        raise ValueError("turnover availability must have one value per row")
    if not 0.0 < stability_threshold <= 1.0:
        raise ValueError("stability_threshold must be in (0, 1]")
    for values, available in ((left, left_available), (right, right_available)):
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise ValueError("lifespan distributions must be finite and nonnegative")
        if not np.allclose(values[available].sum(axis=1), 1.0, rtol=0, atol=1e-9):
            raise ValueError("available lifespan distributions must sum to one")
    known = left_available & right_available
    overlap = np.minimum(left, right).sum(axis=1)
    overlap = np.where(known, np.clip(overlap, 0.0, 1.0), 0.0)
    return TurnoverStability(
        shared_mass=overlap,
        certified=known & (overlap >= stability_threshold - 1e-12),
    )


def closed_window_counts(
    records: np.ndarray,
    population: int,
    start: int,
    end: int,
    as_of: int,
    age_slots: int = RAW_AGE_SLOTS,
) -> ClosedWindowCounts:
    """Aggregate only deaths observable when ``[start, end)`` closes.

    A cohort contributes to an age-specific risk set only after the complete
    quantized age slot has elapsed. Younger survivors are right-censored at
    their currently observed age and are never forced into a finite or tail
    component.
    """

    if type(population) is not int or population <= 0:
        raise ValueError("turnover population must be positive")
    if type(age_slots) is not int or age_slots <= 0:
        raise ValueError("turnover age_slots must be positive")
    if not 0 <= start < end <= as_of:
        raise ValueError("invalid causal birth window")
    if "invalidated" not in (records.dtype.names or ()):
        raise ValueError("turnover records lack invalidation ages")
    if records.dtype["invalidated"].shape[0] < age_slots:
        raise ValueError("turnover timeline has fewer ages than requested")

    chosen = (records["birth_slot"] >= start) & (records["birth_slot"] < end)
    ids = records["segment_ordinal"][chosen].astype(np.int64)
    if np.any(ids < 0) or np.any(ids >= population):
        raise ValueError("turnover record Segment ordinal is outside the population")
    births = records["birth_slot"][chosen].astype(np.int64)
    pages = records["born_pages"][chosen].astype(np.float64)
    events = records["invalidated"][chosen, :age_slots].astype(np.float64)
    available = as_of - births
    born = np.bincount(ids, weights=pages, minlength=population)
    requests = np.bincount(
        ids,
        weights=records["request_count"][chosen],
        minlength=population,
    )
    deaths = np.zeros((population, age_slots), dtype=np.float64)
    at_risk = np.zeros_like(deaths)
    remaining = pages.copy()
    for age in range(age_slots):
        visible = age < available
        visible_ids = ids[visible]
        at_risk[:, age] = np.bincount(
            visible_ids,
            weights=remaining[visible],
            minlength=population,
        )
        observed = events[visible, age]
        if np.any(observed > remaining[visible]):
            raise ValueError("cohort deaths exceed risk population")
        deaths[:, age] = np.bincount(
            visible_ids,
            weights=observed,
            minlength=population,
        )
        remaining[visible] -= observed
    censor_age = np.minimum(available, age_slots)
    alive_by_age = np.bincount(
        ids * (age_slots + 1) + censor_age,
        weights=remaining,
        minlength=population * (age_slots + 1),
    ).reshape(population, age_slots + 1)
    if not np.array_equal(
        deaths.sum(axis=1) + alive_by_age.sum(axis=1),
        born,
    ):
        raise AssertionError("closed-window cohort mass accounting failed")
    return ClosedWindowCounts(
        born=born,
        requests=requests,
        deaths=deaths,
        at_risk=at_risk,
        alive_by_age=alive_by_age,
    )


def normalize_mass(mass: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Normalize row mass while preserving explicit all-zero rows."""

    return np.divide(
        mass,
        total[:, None],
        out=np.zeros_like(mass, dtype=np.float64),
        where=total[:, None] > 0,
    )


def risk_set_distribution(counts: ClosedWindowCounts) -> np.ndarray:
    """Estimate finite-age failure mass and the censored tail by life table."""

    hazard = np.divide(
        counts.deaths,
        counts.at_risk,
        out=np.zeros_like(counts.deaths, dtype=np.float64),
        where=counts.at_risk > 0,
    )
    if np.any(hazard < -1e-12) or np.any(hazard > 1 + 1e-12):
        raise ValueError("turnover age-specific hazard is outside [0, 1]")
    hazard = np.clip(hazard, 0.0, 1.0)
    survival = np.cumprod(1.0 - hazard, axis=1)
    distribution = np.column_stack((
        np.column_stack((np.ones(len(counts.born)), survival[:, :-1]))
        - survival,
        survival[:, -1],
    ))
    distribution[counts.born == 0] = 0.0
    observed = counts.born > 0
    if (
        np.any(distribution < -1e-12)
        or not np.allclose(distribution.sum(axis=1)[observed], 1.0)
    ):
        raise AssertionError("risk-set distribution is invalid")
    return distribution


def aggregate_turnover_bands(distribution: np.ndarray) -> np.ndarray:
    """Compress the fixed 15 finite ages plus tail into the adopted 10 bands."""

    values = np.asarray(distribution, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != RAW_PROFILE_DIMENSIONS:
        raise ValueError("turnover band compression requires a 16-D distribution")
    compressed = np.column_stack([
        values[:, components].sum(axis=1)
        for components in TURNOVER_BAND_COMPONENTS
    ])
    if not np.allclose(compressed.sum(axis=1), values.sum(axis=1)):
        raise AssertionError("turnover band compression lost probability mass")
    return compressed


def estimate_closed_window_profile(
    records: np.ndarray,
    population: int,
    start: int,
    end: int,
    as_of: int,
) -> ClosedWindowProfile:
    """Build the production 16-D raw and 10-D causal closed-window profile."""

    counts = closed_window_counts(
        records,
        population,
        start,
        end,
        as_of,
        RAW_AGE_SLOTS,
    )
    raw = risk_set_distribution(counts)
    return ClosedWindowProfile(
        born=counts.born,
        requests=counts.requests,
        raw_distribution=raw,
        band_distribution=aggregate_turnover_bands(raw),
        age_supported=counts.at_risk > 0,
    )


__all__ = [
    "RAW_AGE_SLOTS",
    "RAW_PROFILE_DIMENSIONS",
    "TURNOVER_BAND_COMPONENTS",
    "TURNOVER_BAND_LABELS",
    "ClosedWindowCounts",
    "ClosedWindowProfile",
    "TurnoverStability",
    "aggregate_turnover_bands",
    "closed_window_counts",
    "estimate_closed_window_profile",
    "normalize_mass",
    "risk_set_distribution",
    "certify_adjacent_turnover_windows",
]
