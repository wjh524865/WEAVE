"""Canonical Segment lifecycle representation and absolute distance."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Sequence, Tuple

from weave.features.profile import LIFECYCLE_COORDINATE_OWN_WRITE, LIFECYCLE_COORDINATES, SegmentProfile


LIFECYCLE_VECTOR_DIMENSIONS = 10
LIFECYCLE_DISTANCE_ID = "normalized_log_bit_absolute_v1"
RAW_LOCAL_UID_REPRESENTATION_ID = "raw_local_uid_v1"
NORMALIZED_LOCAL_UID_REPRESENTATION_ID = "normalized_local_uid_v1"
LIFECYCLE_REPRESENTATION_IDS = (
    RAW_LOCAL_UID_REPRESENTATION_ID,
    NORMALIZED_LOCAL_UID_REPRESENTATION_ID,
)

_DENOMINATOR_SEMANTICS = {
    RAW_LOCAL_UID_REPRESENTATION_ID: "none",
    NORMALIZED_LOCAL_UID_REPRESENTATION_ID: (
        "divide_each_uid_coordinate_by_profile.write_blocks_from_the_"
        "same_profile_period_measured_as_touched_4KiB_write_blocks"
    ),
}


class LifecycleFeatureError(ValueError):
    """Raised when profiles cannot form one comparable lifecycle feature table."""


def lifecycle_representation_denominator_semantics(
    representation_id: str,
) -> str:
    """Return the denominator contract without conflating trace normalization."""

    try:
        return _DENOMINATOR_SEMANTICS[representation_id]
    except KeyError as exc:
        raise LifecycleFeatureError(
            f"unsupported lifecycle representation {representation_id!r}; "
            f"choose from {list(LIFECYCLE_REPRESENTATION_IDS)}"
        ) from exc


@dataclass(frozen=True)
class LifecycleFeature:
    """Log/min-max transformed absolute 10-D lifecycle coordinates."""

    values: Tuple[float, ...]


@dataclass(frozen=True)
class LifecycleFeatureTransform:
    """Frozen log/min-max transform used by persistent lifecycle centers."""

    coordinate: str
    dimension_mins: Tuple[float, ...]
    dimension_spans: Tuple[float, ...]
    representation_id: str = RAW_LOCAL_UID_REPRESENTATION_ID

    def __post_init__(self) -> None:
        if self.representation_id not in LIFECYCLE_REPRESENTATION_IDS:
            raise LifecycleFeatureError(
                f"unsupported lifecycle representation "
                f"{self.representation_id!r}; choose from "
                f"{list(LIFECYCLE_REPRESENTATION_IDS)}"
            )

    @property
    def denominator_semantics(self) -> str:
        return lifecycle_representation_denominator_semantics(
            self.representation_id
        )

    @classmethod
    def fit(
        cls,
        profiles: Mapping[str, SegmentProfile],
        *,
        dimensions: int = LIFECYCLE_VECTOR_DIMENSIONS,
        coordinate: str = LIFECYCLE_COORDINATE_OWN_WRITE,
        representation_id: str = RAW_LOCAL_UID_REPRESENTATION_ID,
    ) -> "LifecycleFeatureTransform":
        logged = _logged_lifecycle_table(
            profiles,
            dimensions=dimensions,
            coordinate=coordinate,
            representation_id=representation_id,
        )
        dimension_mins = tuple(
            min(values[index] for values in logged.values())
            for index in range(dimensions)
        )
        raw_spans = tuple(
            max(values[index] for values in logged.values()) - dimension_mins[index]
            for index in range(dimensions)
        )
        return cls(
            coordinate=coordinate,
            dimension_mins=dimension_mins,
            dimension_spans=tuple(span if span > 0.0 else 1.0 for span in raw_spans),
            representation_id=representation_id,
        )

    def transform_table(
        self,
        profiles: Mapping[str, SegmentProfile],
    ) -> Dict[str, LifecycleFeature]:
        dimensions = len(self.dimension_mins)
        if dimensions != len(self.dimension_spans) or dimensions <= 0:
            raise LifecycleFeatureError("invalid frozen lifecycle transform")
        logged = _logged_lifecycle_table(
            profiles,
            dimensions=dimensions,
            coordinate=self.coordinate,
            representation_id=self.representation_id,
        )
        return {
            stable_id: LifecycleFeature(values=tuple(
                (values[index] - self.dimension_mins[index])
                / self.dimension_spans[index]
                for index in range(dimensions)
            ))
            for stable_id, values in logged.items()
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "coordinate": self.coordinate,
            "representation_id": self.representation_id,
            "denominator_semantics": self.denominator_semantics,
            "dimension_mins": list(self.dimension_mins),
            "dimension_spans": list(self.dimension_spans),
        }


def _logged_lifecycle_table(
    profiles: Mapping[str, SegmentProfile],
    *,
    dimensions: int,
    coordinate: str,
    representation_id: str,
) -> Dict[str, Tuple[float, ...]]:
    if dimensions != LIFECYCLE_VECTOR_DIMENSIONS:
        raise LifecycleFeatureError(
            "lifecycle comparison requires the extracted 10-D BIT fingerprint, "
            f"got dimensions={dimensions}"
        )
    if coordinate not in LIFECYCLE_COORDINATES:
        raise LifecycleFeatureError(
            f"unsupported lifecycle coordinate {coordinate!r}; "
            f"choose from {list(LIFECYCLE_COORDINATES)}"
        )
    if representation_id not in LIFECYCLE_REPRESENTATION_IDS:
        raise LifecycleFeatureError(
            f"unsupported lifecycle representation {representation_id!r}; "
            f"choose from {list(LIFECYCLE_REPRESENTATION_IDS)}"
        )
    if not profiles:
        raise LifecycleFeatureError("lifecycle comparison requires at least one profile")

    logged: Dict[str, Tuple[float, ...]] = {}
    for stable_id, profile in profiles.items():
        if profile.bit_decile_buckets != dimensions or len(
            profile.bit_decile_means
        ) != dimensions:
            raise LifecycleFeatureError(
                f"{stable_id} lacks the required {dimensions}-D BIT lifecycle vector"
            )
        try:
            raw = profile.bit_decile_means_in(coordinate)
            values = tuple(float(value) for value in raw)
        except (TypeError, ValueError) as exc:
            raise LifecycleFeatureError(
                f"{stable_id} cannot use lifecycle coordinate {coordinate!r}: {exc}"
            ) from exc
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise LifecycleFeatureError(f"{stable_id} has an invalid BIT lifecycle vector")
        if representation_id == NORMALIZED_LOCAL_UID_REPRESENTATION_ID:
            try:
                denominator = float(profile.write_blocks)
            except (TypeError, ValueError) as exc:
                raise LifecycleFeatureError(
                    f"{stable_id} cannot use normalized local UID with "
                    f"write_blocks={profile.write_blocks!r}; the denominator "
                    "must be positive touched-4KiB writes from the same "
                    "profile period"
                ) from exc
            if not math.isfinite(denominator) or denominator <= 0.0:
                raise LifecycleFeatureError(
                    f"{stable_id} cannot use normalized local UID with "
                    f"write_blocks={profile.write_blocks!r}; the denominator "
                    "must be positive touched-4KiB writes from the same "
                    "profile period"
                )
            values = tuple(value / denominator for value in values)
        logged[stable_id] = tuple(math.log1p(value) for value in values)
    return logged


def lifecycle_feature_table(
    profiles: Mapping[str, SegmentProfile],
    *,
    dimensions: int = LIFECYCLE_VECTOR_DIMENSIONS,
    coordinate: str = LIFECYCLE_COORDINATE_OWN_WRITE,
    representation_id: str = RAW_LOCAL_UID_REPRESENTATION_ID,
) -> Dict[str, LifecycleFeature]:
    """Fit cohort min-max normalization and return absolute lifecycle vectors."""
    transform = LifecycleFeatureTransform.fit(
        profiles,
        dimensions=dimensions,
        coordinate=coordinate,
        representation_id=representation_id,
    )
    return transform.transform_table(profiles)


def lifecycle_distance(left: LifecycleFeature, right: LifecycleFeature) -> float:
    """Return normalized absolute Euclidean distance in one fitted reference space."""

    if len(left.values) != len(right.values) or not left.values:
        raise ValueError("lifecycle feature dimensions do not match")
    return math.sqrt(sum(
        (left_value - right_value) ** 2
        for left_value, right_value in zip(left.values, right.values)
    ) / len(left.values))


def lifecycle_centroid(
    features: Sequence[LifecycleFeature],
    *,
    weights: Sequence[float] | None = None,
) -> LifecycleFeature:
    """Return an optional-weighted centroid in absolute lifecycle space."""

    if not features:
        raise ValueError("lifecycle centroid requires at least one feature")
    dimensions = len(features[0].values)
    if dimensions <= 0 or any(len(feature.values) != dimensions for feature in features):
        raise ValueError("lifecycle feature dimensions do not match")
    actual_weights = [1.0] * len(features) if weights is None else [float(value) for value in weights]
    if len(actual_weights) != len(features):
        raise ValueError("lifecycle centroid weights do not match feature count")
    if any(not math.isfinite(value) or value < 0.0 for value in actual_weights):
        raise ValueError("lifecycle centroid weights must be finite and non-negative")
    total = sum(actual_weights)
    if total <= 0.0:
        raise ValueError("lifecycle centroid weights must have positive total")
    return LifecycleFeature(values=tuple(
        sum(feature.values[index] * weight for feature, weight in zip(features, actual_weights))
        / total
        for index in range(dimensions)
    ))


__all__ = [
    "LIFECYCLE_DISTANCE_ID",
    "LIFECYCLE_REPRESENTATION_IDS",
    "LIFECYCLE_VECTOR_DIMENSIONS",
    "NORMALIZED_LOCAL_UID_REPRESENTATION_ID",
    "RAW_LOCAL_UID_REPRESENTATION_ID",
    "LifecycleFeature",
    "LifecycleFeatureError",
    "LifecycleFeatureTransform",
    "lifecycle_centroid",
    "lifecycle_distance",
    "lifecycle_feature_table",
    "lifecycle_representation_denominator_semantics",
]
