"""baselines.curve.opportunity: paper comparison implementation."""
from __future__ import annotations
from weave.cluster.state import ClusterState
from baselines.curve.catalog import CurveReferenceState
from baselines.curve.model import EvidenceState
from typing import Mapping
from dataclasses import dataclass
from weave.features.lifecycle import lifecycle_distance


@dataclass(frozen=True)
class MigrationOpportunity:
    segment_id: str
    profile_group_id: str | None
    source_home_class_id: str
    target_home_class_id: str
    recent_write_blocks: int
    window_request_count: int
    unique_vbas_est: int | None
    completed_intervals: int | None
    pending_intervals: int | None
    confidence: float | None
    live_pages: int
    turnover: float
    source_lifecycle_distance: float
    target_lifecycle_distance: float
    lifecycle_distance_gain: float
    opportunity_score: float
    write_window_source: str = "profile_window"

    def to_dict(self) -> dict[str, int | float | str | None]:
        return {
            "segment_id": self.segment_id,
            "score_model": "history_causal_opportunity_v1",
            "profile_group_id": self.profile_group_id,
            "source_home_class_id": self.source_home_class_id,
            "target_home_class_id": self.target_home_class_id,
            "recent_write_blocks": self.recent_write_blocks,
            "window_request_count": self.window_request_count,
            "unique_vbas_est": self.unique_vbas_est,
            "completed_intervals": self.completed_intervals,
            "pending_intervals": self.pending_intervals,
            "confidence": self.confidence,
            "live_pages": self.live_pages,
            "turnover": self.turnover,
            "source_lifecycle_distance": self.source_lifecycle_distance,
            "target_lifecycle_distance": self.target_lifecycle_distance,
            "lifecycle_distance_gain": self.lifecycle_distance_gain,
            "opportunity_score": self.opportunity_score,
            "write_window_source": self.write_window_source,
        }


class MigrationOpportunityScorer:
    """Rank safe repairs without presenting the score as predicted GC pages."""

    def __init__(
        self,
        *,
        state: ClusterState,
        curve_state: CurveReferenceState,
        profile_evidence: Mapping[str, "SegmentProfileEvidence"],
        current_write_blocks: Mapping[str, int] | None = None,
    ) -> None:
        self.state = state
        self.curve_state = curve_state
        self.profile_evidence = profile_evidence
        self.current_write_blocks = current_write_blocks
        self.home_class_by_ssd = curve_state.home_class_by_ssd
        self._class_distances: dict[tuple[str, str], float] = {}

    def estimate(
        self,
        segment_id: str,
        source_ssd: int,
        target_ssd: int,
        live_pages: int,
    ) -> MigrationOpportunity:
        profile = self.state.segments[segment_id].profile
        evidence = self.profile_evidence.get(segment_id)
        segment_state = self.curve_state.segments.get(segment_id)
        profile_group_id = (
            (segment_state.tentative_profile_group_id if segment_state.evidence_state == EvidenceState.TENTATIVE
             else segment_state.bound_profile_group_id)
            if segment_state is not None
            else None
        )
        source_class = self.home_class_by_ssd[source_ssd]
        target_class = self.home_class_by_ssd[target_ssd]
        source_distance = self._class_distance(profile_group_id, source_class)
        target_distance = self._class_distance(profile_group_id, target_class)
        gain = max(0.0, source_distance - target_distance)
        writes = int(
            evidence.window_write_blocks
            if evidence is not None
            else profile.write_blocks if profile is not None else 0
        )
        requests = int(profile.total_writes) if profile is not None else 0
        unique_vbas = int(profile.unique_vbas_est) if profile is not None else 0
        completed = evidence.completed_intervals if evidence is not None else 0
        pending = evidence.pending_intervals if evidence is not None else 0
        confidence = evidence.confidence if evidence is not None else 0.0
        retention = segment_state is not None and segment_state.retention_binding is not None
        if retention:
            if self.current_write_blocks is None:
                raise ValueError("retention opportunity requires current host-history writes")
            writes = self.current_write_blocks[segment_id]
            requests = evidence.request_count if evidence is not None else 0
            unique_vbas = None
        if self.current_write_blocks is not None:
            writes = self.current_write_blocks[segment_id]
        denominator = max(int(live_pages), 1)
        turnover = writes / denominator
        return MigrationOpportunity(
            segment_id=segment_id,
            profile_group_id=profile_group_id,
            source_home_class_id=source_class,
            target_home_class_id=target_class,
            recent_write_blocks=writes,
            window_request_count=requests,
            unique_vbas_est=unique_vbas,
            completed_intervals=completed,
            pending_intervals=pending,
            confidence=confidence,
            live_pages=int(live_pages),
            turnover=turnover,
            source_lifecycle_distance=source_distance,
            target_lifecycle_distance=target_distance,
            lifecycle_distance_gain=gain,
            opportunity_score=turnover * gain,
            write_window_source="host_replay_current_history" if self.current_write_blocks is not None else "profile_window",
        )

    def best_source_key(
        self,
        segment_id: str,
        *,
        source_ssd: int,
        target_ssds: tuple[int, ...],
        live_pages: int,
    ) -> tuple[float, float, int, str]:
        binding = self.curve_state.segments.get(segment_id)
        group = (binding.tentative_profile_group_id if binding.evidence_state == EvidenceState.TENTATIVE
                 else binding.bound_profile_group_id) if binding is not None else None
        targets_by_class = {
            self.home_class_by_ssd[ssd]: ssd
            for ssd in target_ssds if ssd != source_ssd
        }
        if not targets_by_class:
            return (0.0, 0.0, int(live_pages), segment_id)
        best_class = min(targets_by_class, key=lambda cid: (self._class_distance(group, cid), cid))
        best = self.estimate(segment_id, source_ssd, targets_by_class[best_class], live_pages)
        return (-best.opportunity_score, -best.turnover, int(live_pages), segment_id)

    def _class_distance(
        self,
        profile_group_id: str | None,
        class_id: str,
    ) -> float:
        if profile_group_id is None:
            return 0.0
        key = (profile_group_id, class_id)
        cached = self._class_distances.get(key)
        if cached is not None:
            return cached
        group = self.curve_state.profile_groups.get(profile_group_id)
        class_state = self.curve_state.classes[class_id]
        candidates = [
            self.curve_state.profile_groups[item].prototype
            for item in class_state.profile_group_ids
            if item in self.curve_state.profile_groups
        ]
        distance = min(
            (
                lifecycle_distance(group.prototype, candidate)
                for candidate in candidates
            ),
            default=0.0,
        ) if group is not None else 0.0
        self._class_distances[key] = distance
        return distance
