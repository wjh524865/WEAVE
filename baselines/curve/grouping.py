"""baselines.curve.grouping: paper comparison implementation."""
from __future__ import annotations
from weave.features.lifecycle_clustering import AdaptiveLifecycleClusterer
from weave.features.lifecycle import LifecycleFeature
from weave.features.lifecycle import LifecycleFeatureTransform
from typing import Mapping
from weave.features.profile import SegmentProfile
from dataclasses import dataclass


@dataclass(frozen=True)
class ProfileGroupDraft:
    profile_group_id: str
    member_ids: tuple[str, ...]
    prototype: LifecycleFeature
    long_term_write_blocks: float
    planned_wss_blocks: float


@dataclass(frozen=True)
class AdaptiveProfileGroupBuilder:
    """Discover profile geometry without consulting SSD or class resources."""

    max_profile_groups: int = 16
    min_split_gain: float = 0.05
    max_split_iterations: int = 16
    seed_strategy: str = "centroid_two_sweep_v1"

    def build(
        self,
        *,
        profiles: Mapping[str, SegmentProfile],
        planned_wss_by_segment: Mapping[str, float],
        transform: LifecycleFeatureTransform,
    ) -> tuple[ProfileGroupDraft, ...]:
        features = transform.transform_table(profiles)
        return self.build_features(features=features,
            write_blocks_by_segment={sid: profile.write_blocks for sid, profile in profiles.items()},
            planned_wss_by_segment=planned_wss_by_segment)

    def build_features(self, *, features: Mapping[str, LifecycleFeature],
                       write_blocks_by_segment: Mapping[str, float],
                       planned_wss_by_segment: Mapping[str, float]) -> tuple[ProfileGroupDraft, ...]:
        """Shared behavior-only clustering for explicit, already frozen geometry."""
        # Profile Group geometry is behavior-only. Resource mass is aggregated
        # after clustering and must not make a remote low-write profile vanish.
        geometry_weights = {segment_id: 1.0 for segment_id in features}
        clusters = AdaptiveLifecycleClusterer(
            max_clusters=self.max_profile_groups,
            min_members=1,
            min_weight=0.0,
            min_split_gain=self.min_split_gain,
            max_split_iterations=self.max_split_iterations,
            seed_strategy=self.seed_strategy,
        ).cluster(features, geometry_weights)
        return tuple(
            ProfileGroupDraft(
                profile_group_id=f"G{index:03d}",
                member_ids=cluster.member_ids,
                prototype=cluster.centroid,
                long_term_write_blocks=sum(
                    float(write_blocks_by_segment[item])
                    for item in cluster.member_ids
                ),
                planned_wss_blocks=sum(
                    float(planned_wss_by_segment[item])
                    for item in cluster.member_ids
                ),
            )
            for index, cluster in enumerate(clusters)
        )
