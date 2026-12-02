"""baselines.curve.affinity: paper comparison implementation."""
from __future__ import annotations
from weave.features.lifecycle import LifecycleFeature
from typing import Mapping
from typing import Sequence
import numpy as np


def home_affinity_costs(
    *, segment_ids: Sequence[str], ssd_ids: Sequence[int], movable: np.ndarray,
    features_by_segment: Mapping[str, LifecycleFeature],
    home_class_by_ssd: Mapping[int, str],
    prototypes_by_class: Mapping[str, Sequence[LifecycleFeature]],
) -> np.ndarray:
    """Return each actual Segment's excess RMS distance to frozen Home anchors.

    Shared-tail Homes use their closest constituent prototype. Neither a group
    mean nor a previous-window feature may substitute for a missing current
    feature. The caller is responsible for its causal actionability certificate.
    """
    ids, devices = tuple(segment_ids), tuple(ssd_ids)
    movable = np.asarray(movable)
    if movable.dtype.kind != "b" or movable.shape != (len(ids),):
        raise ValueError("movable must be one boolean per Segment")
    if set(home_class_by_ssd) != set(devices):
        raise ValueError("frozen Homes must cover every SSD exactly once")
    if set(home_class_by_ssd.values()) - set(prototypes_by_class):
        raise ValueError("an SSD Home has no frozen prototype")
    active = np.flatnonzero(movable)
    result = np.zeros((len(ids), len(devices)), dtype=np.float64)
    if not len(active):
        return result
    if any(ids[row] not in features_by_segment for row in active):
        raise ValueError("actionable Segment has no current feature")
    coordinates = np.asarray([features_by_segment[ids[row]].values for row in active], dtype=np.float64)
    if coordinates.ndim != 2 or not coordinates.shape[1] or not np.all(np.isfinite(coordinates)):
        raise ValueError("current features must have finite, consistent coordinates")
    by_class = {}
    for class_id, anchors in prototypes_by_class.items():
        if not anchors:
            raise ValueError("a frozen Home must contain at least one prototype")
        vectors = np.asarray([anchor.values for anchor in anchors], dtype=np.float64)
        if (vectors.ndim != 2 or vectors.shape[1] != coordinates.shape[1]
                or not np.all(np.isfinite(vectors))):
            raise ValueError("Home and Segment feature geometry differ")
        # Bounded class-wise vectors avoid constructing an N x SSD x age tensor.
        by_class[class_id] = np.minimum.reduce([
            np.sqrt(np.mean((coordinates - anchor) ** 2, axis=1)) for anchor in vectors
        ])
    for column, ssd in enumerate(devices):
        result[active, column] = by_class[home_class_by_ssd[ssd]]
    result[active] -= result[active].min(axis=1, keepdims=True)
    return result
