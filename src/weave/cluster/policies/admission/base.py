"""Interfaces for cold-start Segment admission policies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from weave.placement.model import SegmentSpec
from weave.cluster.model import AdmissionDecision
from weave.cluster.state import ClusterState


@dataclass(frozen=True)
class AdmissionContext:
    """Inputs available when a new Segment must be placed immediately."""

    state: ClusterState


class AdmissionPolicy(ABC):
    """Place new Segments without moving existing mapped Segments."""

    name: str

    @abstractmethod
    def admit(
        self,
        context: AdmissionContext,
        segment: SegmentSpec,
    ) -> AdmissionDecision:
        """Choose one SSD for ``segment``."""
