"""Logical-WSS turnover profile source for component-role control."""
from __future__ import annotations

from bisect import bisect_right
import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from weave.features.turnover import TURNOVER_BAND_LABELS, certify_adjacent_turnover_windows, estimate_closed_window_profile
from weave.features.turnover_timeline import TurnoverInvalidationTimeline
from weave.trace.global_trace import GlobalTraceManifest
from weave.cluster.catalog import GlobalTraceCatalog
from weave.roles import RoleGenerationRequest
from weave.profiler.source import ComponentDecisionSnapshot, ProfileSnapshot, SegmentProfileSource


def turnover_live_pages_at(
    records: np.ndarray,
    *,
    population: int,
    boundary_slot: int,
) -> np.ndarray:
    """Reconstruct live first-observed versions visible at one logical boundary."""

    chosen = records["birth_slot"] < boundary_slot
    ids = records["segment_ordinal"][chosen].astype(np.int64)
    births = records["birth_slot"][chosen].astype(np.int64)
    born = records["born_pages"][chosen].astype(np.int64)
    events = records["invalidated"][chosen].astype(np.int64)
    visible_ages = np.minimum(boundary_slot - births, events.shape[1])
    invalidated = np.zeros(len(ids), dtype=np.int64)
    for age in range(events.shape[1]):
        visible = age < visible_ages
        invalidated[visible] += events[visible, age]
    if np.any(invalidated > born):
        raise ValueError("visible turnover invalidations exceed cohort births")
    live = np.bincount(
        ids,
        weights=born - invalidated,
        minlength=population,
    )
    return np.rint(live).astype(np.int64)


def build_turnover_decision(
    timeline: TurnoverInvalidationTimeline,
    *,
    boundary_slot: int,
    profile_window_slots: int,
    resource_window_slots: int,
    min_requests: int,
    min_born_pages: int,
    device_count: int,
    resident_ordinals: Sequence[int] | np.ndarray | None = None,
    decision_timestamp_us: int | None = None,
    live_pages: np.ndarray | None = None,
    live_pages_source: str | None = None,
    stability_threshold: float = 0.70,
) -> tuple[RoleGenerationRequest, ComponentDecisionSnapshot]:
    """Adapt one causal boundary to role-generation and migration facts."""

    if boundary_slot < profile_window_slots:
        raise ValueError("profile window is not closed at the requested boundary")
    population = len(timeline.catalog)
    profile_start = boundary_slot - profile_window_slots
    profile = estimate_closed_window_profile(
        timeline.records,
        population,
        profile_start,
        boundary_slot,
        boundary_slot,
    )
    resource_start = max(0, boundary_slot - resource_window_slots)
    resource = estimate_closed_window_profile(
        timeline.records,
        population,
        resource_start,
        boundary_slot,
        boundary_slot,
    )
    available = (
        (profile.requests >= min_requests)
        & (profile.born >= min_born_pages)
    )
    profiles = profile.band_distribution.copy()
    profiles[~available] = 0.0
    if live_pages is None:
        live = turnover_live_pages_at(
            timeline.records,
            population=population,
            boundary_slot=boundary_slot,
        )
        resolved_live_pages_source = "truncated_timeline_estimate"
    else:
        live = np.asarray(live_pages, dtype=np.int64)
        if live.shape != (population,) or np.any(live < 0):
            raise ValueError("explicit turnover live pages must cover the population")
        resolved_live_pages_source = live_pages_source or "caller_supplied"
    ordinals = (
        np.arange(population, dtype=np.int64)
        if resident_ordinals is None
        else np.asarray(resident_ordinals, dtype=np.int64)
    )
    if (
        ordinals.ndim != 1
        or np.any(ordinals < 0)
        or np.any(ordinals >= population)
        or len(np.unique(ordinals)) != len(ordinals)
    ):
        raise ValueError("resident turnover ordinals are invalid")
    if decision_timestamp_us is None:
        decision_timestamp_us = int(
            timeline.slots[boundary_slot - 1]["last_timestamp_us"]
        ) + 1
    catalog = [timeline.catalog[int(index)] for index in ordinals]
    previous_start = profile_start - profile_window_slots
    if previous_start >= 0:
        previous = estimate_closed_window_profile(
            timeline.records,
            population,
            previous_start,
            profile_start,
            profile_start,
        )
        previous_available = (
            (previous.requests >= min_requests)
            & (previous.born >= min_born_pages)
        )
        stability = certify_adjacent_turnover_windows(
            previous.band_distribution,
            profile.band_distribution,
            previous_available=previous_available,
            current_available=available,
            stability_threshold=stability_threshold,
        )
        shared_mass = stability.shared_mass
        certified = stability.certified
    else:
        shared_mass = np.zeros(population, dtype=np.float64)
        certified = np.zeros(population, dtype=np.bool_)

    snapshot_id = f"turnover-window-{profile_start:04d}-{boundary_slot:04d}"
    request = RoleGenerationRequest(
        snapshot_id=(
            snapshot_id
        ),
        representation_id="turnover-risk-set-band10-v1",
        component_labels=tuple(TURNOVER_BAND_LABELS),
        segment_ids=tuple(item[0] for item in catalog),
        volume_ids=tuple(item[1] for item in catalog),
        profiles=profiles[ordinals],
        profile_window_pages=np.rint(profile.born[ordinals]).astype(np.int64),
        host_write_pages=np.rint(resource.born[ordinals]).astype(np.int64),
        live_pages=live[ordinals],
        mature=available[ordinals],
        device_count=device_count,
        decision_timestamp_us=decision_timestamp_us,
        metadata={
            "logical_clock": "accepted_4KiB_host_write_pages",
            "profile_window_slots": [profile_start, boundary_slot],
            "resource_window_slots": [resource_start, boundary_slot],
            "live_pages_source": resolved_live_pages_source,
            "min_requests": min_requests,
            "min_born_pages": min_born_pages,
            "stability_threshold": stability_threshold,
        },
    )
    decision = ComponentDecisionSnapshot(
        snapshot_id=snapshot_id,
        representation_id=request.representation_id,
        component_labels=request.component_labels,
        segment_ids=request.segment_ids,
        volume_ids=request.volume_ids or tuple("" for _ in request.segment_ids),
        profiles=request.profiles,
        host_write_pages=request.host_write_pages,
        available=request.mature,
        certified=certified[ordinals],
        shared_mass=shared_mass[ordinals],
        profile_window_slots=(profile_start, boundary_slot),
        resource_window_slots=(resource_start, boundary_slot),
    )
    return request, decision


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TurnoverProfileSource(SegmentProfileSource):
    """Publish one non-overlapping 2-WSS component decision per barrier."""

    name = "turnover"
    observes_host_writes = False
    decision_coordinate = "host_write_wss"

    def __init__(
        self,
        *,
        timeline_root: Path | str,
        trace_manifest: GlobalTraceManifest,
        catalog: GlobalTraceCatalog,
        horizon_seconds: int,
        device_count: int,
        slot_wss: float = 0.1,
        profile_window_wss: float = 2.0,
        resource_window_wss: float = 2.0,
        scheduling_window_wss: float = 2.0,
        min_requests: int = 100,
        min_born_pages: int = 100,
        stability_threshold: float = 0.70,
    ) -> None:
        self.timeline = TurnoverInvalidationTimeline(Path(timeline_root))
        self.horizon_seconds = horizon_seconds
        self.device_count = device_count
        self.slot_wss = float(slot_wss)
        self.profile_window_slots = self._slots(profile_window_wss)
        self.resource_window_slots = self._slots(resource_window_wss)
        self.scheduling_window_slots = self._slots(scheduling_window_wss)
        if not (
            self.profile_window_slots
            == self.resource_window_slots
            == self.scheduling_window_slots
        ):
            raise ValueError(
                "turnover profile, resource, and scheduling windows must match"
            )
        if min_requests <= 0 or min_born_pages <= 0:
            raise ValueError("turnover support thresholds must be positive")
        if not 0.0 < stability_threshold <= 1.0:
            raise ValueError("stability_threshold must be in (0, 1]")
        self.stability_threshold = float(stability_threshold)
        self.min_requests = int(min_requests)
        self.min_born_pages = int(min_born_pages)
        expected_slot_pages = (
            int(self.timeline.identity["reference_wss_pages"]) * self.slot_wss
        )
        if abs(int(self.timeline.slots[0]["pages"]) - expected_slot_pages) > 1.0:
            raise ValueError("slot_wss disagrees with the turnover timeline")
        if (
            self.timeline.identity.get("trace_manifest_sha256")
            != _sha256(trace_manifest.manifest_path)
        ):
            raise ValueError("turnover timeline and replay trace manifest differ")

        catalog_ids = {
            segment.segment_id(index)
            for segment in catalog.volumes.values()
            for index in range(segment.segment_count)
        }
        timeline_ids = {item[0] for item in self.timeline.catalog}
        if catalog_ids != timeline_ids:
            raise ValueError("turnover timeline and replay Segment catalogs differ")
        first_by_volume = {
            item.volume_id: item.first_write_timestamp_us
            for item in trace_manifest.volumes
        }
        self._arrival_by_ordinal = np.asarray([
            (
                first_by_volume[volume]
                if first_by_volume[volume] is not None
                else np.iinfo(np.int64).max
            )
            for _, volume in self.timeline.catalog
        ], dtype=np.int64)
        self._decision_slots: list[int] = []
        self._decision_timestamps: list[int] = []
        for boundary in range(
            self.scheduling_window_slots,
            self.timeline.complete_slot_count + 1,
            self.scheduling_window_slots,
        ):
            timestamp = self.timeline.boundary_timestamp_us(boundary)
            if self._decision_timestamps and timestamp <= self._decision_timestamps[-1]:
                raise ValueError(
                    "turnover logical barriers do not have strict timestamp order"
                )
            self._decision_slots.append(boundary)
            self._decision_timestamps.append(timestamp)
        self._slot_by_decision_timestamp = dict(zip(
            self._decision_timestamps,
            self._decision_slots,
        ))

    def _slots(self, wss: float) -> int:
        value = float(wss) / self.slot_wss
        rounded = round(value)
        if not np.isclose(value, rounded) or rounded <= 0:
            raise ValueError("WSS interval is not an integer timeline slot count")
        return int(rounded)

    def next_decision_timestamp_us(self, after_timestamp_us: int) -> int | None:
        index = bisect_right(self._decision_timestamps, after_timestamp_us)
        return (
            self._decision_timestamps[index]
            if index < len(self._decision_timestamps)
            else None
        )

    def observe(
        self,
        *,
        segment_id: str,
        timestamp_us: int,
        lba_4k: int,
        length_4k: int,
    ) -> None:
        raise RuntimeError("turnover profile source consumes its immutable fact timeline")

    def snapshot(self, decision_timestamp_us: int) -> ProfileSnapshot:
        boundary = self._slot_by_decision_timestamp.get(decision_timestamp_us)
        request = None
        decision = None
        if boundary is not None:
            resident_ordinals = np.flatnonzero(
                self._arrival_by_ordinal < decision_timestamp_us
            )
            request, decision = build_turnover_decision(
                self.timeline,
                boundary_slot=boundary,
                profile_window_slots=self.profile_window_slots,
                resource_window_slots=self.resource_window_slots,
                min_requests=self.min_requests,
                min_born_pages=self.min_born_pages,
                stability_threshold=self.stability_threshold,
                device_count=self.device_count,
                resident_ordinals=resident_ordinals,
                decision_timestamp_us=decision_timestamp_us,
                live_pages=np.ones(len(self.timeline.catalog), dtype=np.int64),
                live_pages_source="placeholder_pending_checkpoint",
            )
        return ProfileSnapshot(
            decision_timestamp_us=decision_timestamp_us,
            horizon_seconds=self.horizon_seconds,
            profiles={},
            evidence={},
            role_generation_request=request,
            component_decision=decision,
        )

    def diagnostics(self) -> Mapping[str, object]:
        return {
            "profile_source": self.name,
            "decision_coordinate": self.decision_coordinate,
            "slot_wss": self.slot_wss,
            "profile_window_slots": self.profile_window_slots,
            "resource_window_slots": self.resource_window_slots,
            "scheduling_window_slots": self.scheduling_window_slots,
            "min_requests": self.min_requests,
            "min_born_pages": self.min_born_pages,
            "complete_slot_count": self.timeline.complete_slot_count,
        }


class TurnoverScheduleSource(TurnoverProfileSource):
    """Expose the same logical barriers without computing Segment profiles."""

    name = "turnover_schedule"
    supplies_profiles = False

    def snapshot(self, decision_timestamp_us: int) -> ProfileSnapshot:
        if decision_timestamp_us not in self._slot_by_decision_timestamp:
            raise ValueError("turnover schedule snapshot is not on a logical barrier")
        return ProfileSnapshot(
            decision_timestamp_us=decision_timestamp_us,
            horizon_seconds=self.horizon_seconds,
            profiles={},
            evidence={},
        )


__all__ = [
    "TurnoverProfileSource",
    "TurnoverScheduleSource",
    "build_turnover_decision",
    "turnover_live_pages_at",
]
