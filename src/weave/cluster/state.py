"""Cluster-level Segment→SSD state used by online policies."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from weave.placement.model import SSDDeviceSpec, SegmentSpec
from weave.features.profile import SegmentProfile
from weave.placement.problem import BalanceGuardrails, DeviceResourceBounds, PlacementInputError, ResourceVector, bounds_for_problem, load_within_upper, segment_resources, validate_groups
from weave.placement.problem import PlacementProblem


class ClusterStateError(ValueError):
    """Raised when a cluster state or mapping is malformed."""


def _resources_allow_missing_profile(segment: SegmentSpec) -> ResourceVector:
    profile = segment.profile
    return ResourceVector(
        float(segment.allocated_capacity_blocks),
        float(profile.unique_vbas_est if profile is not None else 0.0),
        float(profile.write_blocks if profile is not None else 0.0),
    )


@dataclass(frozen=True)
class ClusterState:
    """A cluster mapping snapshot.

    ``src/simulator`` remains the single-SSD simulator.  This object is the
    cluster-level owner of Segment→SSD mappings used by admission and migration
    policies.
    """

    devices: Sequence[SSDDeviceSpec]
    segments: Mapping[str, SegmentSpec]
    assignments: Mapping[str, int]
    guardrails: BalanceGuardrails | None = None

    def __post_init__(self) -> None:
        devices = tuple(self.devices)
        segments = dict(self.segments)
        assignments = dict(self.assignments)
        device_ids = {device.ssd_id for device in devices}
        if len(device_ids) != len(devices):
            raise ClusterStateError("duplicate SSD ids")
        missing = sorted(set(assignments) - set(segments))
        if missing:
            raise ClusterStateError(
                "assignments reference unknown segments: "
                + ", ".join(missing[:5])
            )
        bad_devices = sorted(set(assignments.values()) - device_ids)
        if bad_devices:
            raise ClusterStateError(
                "assignments reference unknown SSDs: "
                + ", ".join(str(value) for value in bad_devices[:5])
            )
        object.__setattr__(self, "devices", devices)
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "assignments", assignments)

    @classmethod
    def from_problem_and_groups(
        cls,
        problem: PlacementProblem,
        groups: Sequence[Sequence[SegmentSpec]],
    ) -> "ClusterState":
        assignments: dict[str, int] = {}
        segments = {segment.stable_id: segment for segment in problem.segments}
        if len(groups) != len(problem.devices):
            raise ClusterStateError("group count must match device count")
        for device, group in zip(problem.devices, groups):
            for segment in group:
                assignments[segment.stable_id] = device.ssd_id
        return cls(
            devices=problem.devices,
            segments=segments,
            assignments=assignments,
            guardrails=problem.guardrails,
        )

    @property
    def ssd_ids(self) -> tuple[int, ...]:
        return tuple(device.ssd_id for device in self.devices)

    def device(self, ssd_id: int) -> SSDDeviceSpec:
        for device in self.devices:
            if device.ssd_id == ssd_id:
                return device
        raise ClusterStateError(f"unknown SSD id {ssd_id}")

    def assigned_segments(self, ssd_id: int) -> tuple[SegmentSpec, ...]:
        self.device(ssd_id)
        return tuple(
            self.segments[segment_id]
            for segment_id, assigned_ssd in self.assignments.items()
            if assigned_ssd == ssd_id
        )

    def load_for_ssd(self, ssd_id: int) -> ResourceVector:
        total = ResourceVector()
        for segment in self.assigned_segments(ssd_id):
            total = total + _resources_allow_missing_profile(segment)
        return total

    def loads_by_ssd(self) -> dict[int, ResourceVector]:
        loads = {ssd_id: ResourceVector() for ssd_id in self.ssd_ids}
        for segment_id, ssd_id in self.assignments.items():
            loads[ssd_id] = (
                loads[ssd_id]
                + _resources_allow_missing_profile(self.segments[segment_id])
            )
        return loads

    def profiled_problem(self) -> PlacementProblem:
        return PlacementProblem(
            segments=tuple(self.segments.values()),
            devices=self.devices,
            guardrails=self.guardrails
            if self.guardrails is not None
            else BalanceGuardrails(0.0, 0.0, 0.0),
        )

    def upper_bounds_by_ssd(self) -> dict[int, DeviceResourceBounds]:
        if self.guardrails is None:
            return {}
        if any(segment.profile is None for segment in self.segments.values()):
            return {}
        total_write_blocks = sum(
            float(segment.profile.write_blocks)
            for segment in self.segments.values()
            if segment.profile is not None
        )
        if total_write_blocks <= 0.0:
            return {}
        problem = self.profiled_problem()
        return {
            device.ssd_id: bounds
            for device, bounds in zip(problem.devices, bounds_for_problem(problem))
        }

    def observed_upper_bounds_by_ssd(self) -> dict[int, DeviceResourceBounds]:
        """Bounds over nominal capacity plus currently observable profiles.

        Online D2 cannot invent WSS/write load for newly admitted Segments.
        Capacity therefore covers every mapped Segment, while WSS/write totals
        cover only the profiled cohort. D1 keeps using ``can_place`` and does
        not interpret a partial cohort as a final cluster target.
        """

        if self.guardrails is None or not self.segments:
            return {}
        total = ResourceVector()
        for segment in self.segments.values():
            total = total + _resources_allow_missing_profile(segment)
        total_device_capacity = sum(
            device.user_capacity_blocks for device in self.devices
        )
        eps = self.guardrails.as_vector()
        result = {}
        for device in self.devices:
            target = total.scale(
                device.user_capacity_blocks / total_device_capacity
            )
            lower = ResourceVector(
                max(0.0, target.allocated_capacity_blocks * (1.0 - eps.allocated_capacity_blocks)),
                max(0.0, target.wss_blocks * (1.0 - eps.wss_blocks)),
                max(0.0, target.write_blocks * (1.0 - eps.write_blocks)),
            )
            upper = ResourceVector(
                min(
                    target.allocated_capacity_blocks * (1.0 + eps.allocated_capacity_blocks),
                    float(device.user_capacity_blocks),
                ),
                target.wss_blocks * (1.0 + eps.wss_blocks),
                target.write_blocks * (1.0 + eps.write_blocks),
            )
            result[device.ssd_id] = DeviceResourceBounds(target, lower, upper)
        return result

    def can_place(self, segment: SegmentSpec, ssd_id: int) -> bool:
        device = self.device(ssd_id)
        candidate = (
            self.load_for_ssd(ssd_id) + _resources_allow_missing_profile(segment)
        )
        if candidate.allocated_capacity_blocks > device.user_capacity_blocks:
            return False
        bounds = self.upper_bounds_by_ssd()
        if bounds:
            try:
                exact_load = self.load_for_ssd(ssd_id) + segment_resources(segment)
            except PlacementInputError:
                return True
            return load_within_upper(exact_load, bounds[ssd_id])
        return True

    def with_assignment(
        self,
        segment: SegmentSpec,
        ssd_id: int,
    ) -> "ClusterState":
        self.device(ssd_id)
        segments = dict(self.segments)
        assignments = dict(self.assignments)
        segments[segment.stable_id] = segment
        assignments[segment.stable_id] = ssd_id
        return ClusterState(
            devices=self.devices,
            segments=segments,
            assignments=assignments,
            guardrails=self.guardrails,
        )

    def with_admissions(
        self,
        segments: Sequence[SegmentSpec],
        target_ssd_ids: Sequence[int],
    ) -> "ClusterState":
        """Apply one ordered admission batch with a single mapping copy."""

        if len(segments) != len(target_ssd_ids):
            raise ClusterStateError("admission batch segment/target length mismatch")
        device_ids = set(self.ssd_ids)
        updated_segments = dict(self.segments)
        updated_assignments = dict(self.assignments)
        for segment, ssd_id in zip(segments, target_ssd_ids):
            if ssd_id not in device_ids:
                raise ClusterStateError(f"unknown SSD id {ssd_id}")
            if segment.stable_id in updated_segments:
                raise ClusterStateError(
                    f"admission batch repeats Segment {segment.stable_id}"
                )
            updated_segments[segment.stable_id] = segment
            updated_assignments[segment.stable_id] = ssd_id
        return ClusterState(
            devices=self.devices,
            segments=updated_segments,
            assignments=updated_assignments,
            guardrails=self.guardrails,
        )

    def with_assignments(self, assignments: Mapping[str, int]) -> "ClusterState":
        return ClusterState(
            devices=self.devices,
            segments=self.segments,
            assignments=dict(assignments),
            guardrails=self.guardrails,
        )

    def with_profiles(
        self,
        profiles: Mapping[str, SegmentProfile],
        *,
        clear_missing: bool = True,
    ) -> "ClusterState":
        unknown = sorted(set(profiles) - set(self.segments))
        if unknown:
            raise ClusterStateError(
                "profiles reference unknown segments: " + ", ".join(unknown[:5])
            )
        segments = {
            segment_id: replace(
                segment,
                profile=(
                    profiles.get(segment_id)
                    if clear_missing
                    else profiles.get(segment_id, segment.profile)
                ),
            )
            for segment_id, segment in self.segments.items()
        }
        return ClusterState(
            devices=self.devices,
            segments=segments,
            assignments=self.assignments,
            guardrails=self.guardrails,
        )

    def validate_complete_guardrails(self) -> bool:
        if self.guardrails is None:
            return True
        problem = self.profiled_problem()
        groups = [self.assigned_segments(device.ssd_id) for device in self.devices]
        return validate_groups(problem, groups).feasible
