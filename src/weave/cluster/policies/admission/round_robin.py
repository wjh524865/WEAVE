"""Round-robin cold-start admission policy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from weave.placement.model import SegmentSpec
from weave.cluster.model import AdmissionDecision
from weave.cluster.state import ClusterStateError
from weave.cluster.policies.admission.base import AdmissionContext, AdmissionPolicy


@dataclass
class RoundRobinAdmissionPolicy(AdmissionPolicy):
    """Assign new Segments to feasible SSDs by a rotating cursor."""

    cursor: int = 0
    name: str = "round_robin"

    def admit(
        self,
        context: AdmissionContext,
        segment: SegmentSpec,
    ) -> AdmissionDecision:
        ssd_ids = context.state.ssd_ids
        if not ssd_ids:
            raise ClusterStateError("cannot admit into an empty cluster")
        start = self.cursor % len(ssd_ids)
        for offset in range(len(ssd_ids)):
            index = (start + offset) % len(ssd_ids)
            ssd_id = ssd_ids[index]
            if context.state.can_place(segment, ssd_id):
                self.cursor = (index + 1) % len(ssd_ids)
                return AdmissionDecision(
                    policy=self.name,
                    segment_id=segment.stable_id,
                    target_ssd_id=ssd_id,
                    next_cursor=self.cursor,
                    diagnostics={
                        "start_cursor": start,
                        "probes": offset + 1,
                    },
                )
        raise ClusterStateError(
            f"no feasible SSD for cold-start segment {segment.stable_id}"
        )

    def admit_many(
        self,
        context: AdmissionContext,
        segments: Sequence[SegmentSpec],
    ) -> tuple[AdmissionDecision, ...]:
        """Place an unprofiled batch without rebuilding ClusterState per Segment."""

        if any(segment.profile is not None for segment in segments):
            state = context.state
            decisions = []
            for segment in segments:
                decision = self.admit(AdmissionContext(state), segment)
                state = state.with_assignment(segment, decision.target_ssd_id)
                decisions.append(decision)
            return tuple(decisions)
        ssd_ids = context.state.ssd_ids
        if not ssd_ids:
            raise ClusterStateError("cannot admit into an empty cluster")
        devices = {
            device.ssd_id: device for device in context.state.devices
        }
        allocated = {ssd_id: 0 for ssd_id in ssd_ids}
        for segment_id, ssd_id in context.state.assignments.items():
            allocated[ssd_id] += context.state.segments[
                segment_id
            ].allocated_capacity_blocks
        decisions = []
        for segment in segments:
            start = self.cursor % len(ssd_ids)
            for offset in range(len(ssd_ids)):
                index = (start + offset) % len(ssd_ids)
                ssd_id = ssd_ids[index]
                if (
                    allocated[ssd_id] + segment.allocated_capacity_blocks
                    > devices[ssd_id].user_capacity_blocks
                ):
                    continue
                allocated[ssd_id] += segment.allocated_capacity_blocks
                self.cursor = (index + 1) % len(ssd_ids)
                decisions.append(AdmissionDecision(
                    policy=self.name,
                    segment_id=segment.stable_id,
                    target_ssd_id=ssd_id,
                    next_cursor=self.cursor,
                    diagnostics={
                        "start_cursor": start,
                        "probes": offset + 1,
                        "batch_fast_path": True,
                    },
                ))
                break
            else:
                raise ClusterStateError(
                    f"no feasible SSD for cold-start segment {segment.stable_id}"
                )
        return tuple(decisions)
