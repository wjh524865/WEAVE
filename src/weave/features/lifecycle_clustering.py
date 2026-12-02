"""weave.features.lifecycle_clustering: paper comparison implementation."""
from __future__ import annotations
from weave.features.lifecycle import LifecycleFeature
from typing import Mapping
from dataclasses import dataclass
from weave.features.lifecycle import lifecycle_centroid
from weave.features.lifecycle import lifecycle_distance
import math
import numpy as np


class LifecycleClusteringError(ValueError):
    """Raised when lifecycle features cannot form a valid clustering."""


@dataclass(frozen=True)
class LifecycleCluster:
    member_ids: tuple[str, ...]
    centroid: LifecycleFeature
    weight: float


@dataclass(frozen=True)
class AdaptiveLifecycleClusterer:
    """Bisect profile geometry without using placement-resource balance."""

    max_clusters: int
    min_members: int = 1
    min_weight: float = 0.0
    min_split_gain: float = 0.05
    max_split_iterations: int = 16
    seed_strategy: str = "centroid_two_sweep_v1"

    def __post_init__(self) -> None:
        if self.max_clusters <= 0:
            raise ValueError("max_clusters must be positive")
        if self.min_members <= 0:
            raise ValueError("min_members must be positive")
        if not math.isfinite(self.min_weight) or self.min_weight < 0.0:
            raise ValueError("min_weight must be finite and non-negative")
        if not 0.0 <= self.min_split_gain <= 1.0:
            raise ValueError("min_split_gain must be between zero and one")
        if self.max_split_iterations <= 0:
            raise ValueError("max_split_iterations must be positive")
        if self.seed_strategy not in {
            "exact_farthest_pair",
            "centroid_two_sweep_v1",
        }:
            raise ValueError(
                "seed_strategy must be exact_farthest_pair or "
                "centroid_two_sweep_v1"
            )

    def cluster(
        self,
        features: Mapping[str, LifecycleFeature],
        weights: Mapping[str, float],
    ) -> tuple[LifecycleCluster, ...]:
        if not features:
            raise LifecycleClusteringError("lifecycle clustering requires features")
        if set(features) != set(weights):
            raise LifecycleClusteringError("feature and weight identities differ")
        if any(not math.isfinite(value) or value < 0.0 for value in weights.values()):
            raise LifecycleClusteringError("cluster weights must be finite and non-negative")
        if sum(weights.values()) <= 0.0:
            raise LifecycleClusteringError("cluster weights must have positive total")

        members: list[tuple[str, ...]] = [tuple(sorted(features))]
        split_cache: dict[tuple[str, ...], _SplitCandidate | None] = {}
        while len(members) < min(self.max_clusters, len(features)):
            best_index = -1
            best: _SplitCandidate | None = None
            for index, candidate_members in enumerate(members):
                if candidate_members not in split_cache:
                    split_cache[candidate_members] = self._best_split(
                        candidate_members,
                        features,
                        weights,
                    )
                candidate = split_cache[candidate_members]
                if candidate is None:
                    continue
                if best is None or candidate.gain_ratio > best.gain_ratio:
                    best = candidate
                    best_index = index
            if best is None:
                break
            members.pop(best_index)
            members.extend((best.left, best.right))

        return tuple(
            LifecycleCluster(
                member_ids=cluster_members,
                centroid=self._centroid(cluster_members, features, weights),
                weight=sum(weights[item] for item in cluster_members),
            )
            for cluster_members in sorted(members, key=lambda item: item[0])
        )

    def _best_split(
        self,
        members: tuple[str, ...],
        features: Mapping[str, LifecycleFeature],
        weights: Mapping[str, float],
    ) -> "_SplitCandidate | None":
        if len(members) < self.min_members * 2:
            return None
        before = self._sse(members, features, weights)
        if before <= 0.0 or not math.isfinite(before):
            return None
        left, right = self._bisect(members, features, weights)
        if not left or not right:
            return None
        if (
            len(left) < self.min_members
            or len(right) < self.min_members
            or sum(weights[item] for item in left) < self.min_weight
            or sum(weights[item] for item in right) < self.min_weight
        ):
            return None
        after = self._sse(left, features, weights) + self._sse(
            right,
            features,
            weights,
        )
        gain = (before - after) / before
        if gain < self.min_split_gain:
            return None
        return _SplitCandidate(left, right, gain, after)

    def _bisect(
        self,
        members: tuple[str, ...],
        features: Mapping[str, LifecycleFeature],
        weights: Mapping[str, float],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        left_seed, right_seed = self._farthest_pair(members, features)
        left_centroid = features[left_seed]
        right_centroid = features[right_seed]
        left: tuple[str, ...] = ()
        right: tuple[str, ...] = ()
        for _ in range(self.max_split_iterations):
            next_left: list[str] = []
            next_right: list[str] = []
            for item in members:
                if lifecycle_distance(features[item], left_centroid) <= lifecycle_distance(
                    features[item], right_centroid
                ):
                    next_left.append(item)
                else:
                    next_right.append(item)
            if not next_left or not next_right:
                return (), ()
            left = tuple(sorted(next_left))
            right = tuple(sorted(next_right))
            new_left = self._centroid(left, features, weights)
            new_right = self._centroid(right, features, weights)
            if new_left == left_centroid and new_right == right_centroid:
                break
            left_centroid, right_centroid = new_left, new_right
        return left, right

    def _farthest_pair(
        self,
        members: tuple[str, ...],
        features: Mapping[str, LifecycleFeature],
    ) -> tuple[str, str]:
        if self.seed_strategy == "centroid_two_sweep_v1":
            dimensions = len(features[members[0]].values)
            center = tuple(
                sum(features[item].values[index] for item in members) / len(members)
                for index in range(dimensions)
            )
            left = self._farthest_from(members, features, center)
            right = self._farthest_from(members, features, features[left].values)
            return left, right

        try:
            import numpy as np
        except ImportError:
            best = (members[0], members[0])
            best_distance = -1.0
            for left in members:
                for right in members:
                    distance = self._squared_distance(
                        features[left].values,
                        features[right].values,
                    )
                    if distance > best_distance:
                        best = (left, right)
                        best_distance = distance
            return best

        vectors = np.asarray([features[item].values for item in members], dtype=np.float64)
        bytes_per_left = max(1, vectors.shape[0] * vectors.shape[1] * 8)
        chunk_size = max(1, min(len(members), (64 * 1024 * 1024) // bytes_per_left))
        best_flat = 0
        best_distance = -1.0
        for start in range(0, len(members), chunk_size):
            stop = min(len(members), start + chunk_size)
            differences = vectors[start:stop, None, :] - vectors[None, :, :]
            distances = np.sum(differences * differences, axis=2)
            local_flat = int(np.argmax(distances))
            local_distance = float(distances.flat[local_flat])
            if local_distance > best_distance:
                left_offset, right_index = divmod(local_flat, len(members))
                best_flat = (start + left_offset) * len(members) + right_index
                best_distance = local_distance
        left_index, right_index = divmod(best_flat, len(members))
        return members[left_index], members[right_index]

    @classmethod
    def _farthest_from(
        cls,
        members: tuple[str, ...],
        features: Mapping[str, LifecycleFeature],
        target: tuple[float, ...],
    ) -> str:
        chosen = members[0]
        chosen_distance = cls._squared_distance(features[chosen].values, target)
        for item in members[1:]:
            distance = cls._squared_distance(features[item].values, target)
            if distance > chosen_distance:
                chosen = item
                chosen_distance = distance
        return chosen

    @staticmethod
    def _squared_distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        return sum((a - b) ** 2 for a, b in zip(left, right))

    @staticmethod
    def _centroid(
        members: tuple[str, ...],
        features: Mapping[str, LifecycleFeature],
        weights: Mapping[str, float],
    ) -> LifecycleFeature:
        return lifecycle_centroid(
            [features[item] for item in members],
            weights=[weights[item] for item in members],
        )

    def _sse(
        self,
        members: tuple[str, ...],
        features: Mapping[str, LifecycleFeature],
        weights: Mapping[str, float],
    ) -> float:
        centroid = self._centroid(members, features, weights)
        return sum(
            weights[item] * lifecycle_distance(features[item], centroid) ** 2
            for item in members
        )


@dataclass(frozen=True)
class _SplitCandidate:
    left: tuple[str, ...]
    right: tuple[str, ...]
    gain_ratio: float
    after_sse: float
