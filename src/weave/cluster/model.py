"""Shared cluster-simulator data models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Tuple


@dataclass(frozen=True)
class AdmissionDecision:
    """One cold-start placement decision for a newly admitted Segment."""

    policy: str
    segment_id: str
    target_ssd_id: int
    next_cursor: int | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "policy": self.policy,
            "segment_id": self.segment_id,
            "target_ssd_id": self.target_ssd_id,
            "diagnostics": dict(self.diagnostics),
        }
        if self.next_cursor is not None:
            payload["next_cursor"] = self.next_cursor
        return payload


@dataclass(frozen=True)
class MigrationMove:
    """Move one Segment from its current SSD to another SSD.

    This is cluster-level intent only.  The later cluster simulator execution
    turns it into target-SSD writes plus source-SSD invalidations.
    """

    segment_id: str
    source_ssd_id: int
    target_ssd_id: int
    estimated_live_pages: int = 0
    reason: str = ""
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_ssd_id == self.target_ssd_id:
            raise ValueError("migration move source and target must differ")
        if self.estimated_live_pages < 0:
            raise ValueError("estimated_live_pages must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "source_ssd_id": self.source_ssd_id,
            "target_ssd_id": self.target_ssd_id,
            "estimated_live_pages": self.estimated_live_pages,
            "reason": self.reason,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class MigrationPlan:
    """A pluggable migration policy output."""

    policy: str
    moves: Tuple[MigrationMove, ...] = ()
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    # None lets generic policies use the capacity packer. An explicit schedule
    # is an ordered, all-or-nothing validation contract, not a packing hint.
    execution_batches: Tuple[Tuple[str, ...], ...] | None = None

    def __post_init__(self) -> None:
        if self.execution_batches is not None:
            ordered = tuple(sid for batch in self.execution_batches for sid in batch)
            if (any(not batch for batch in self.execution_batches)
                    or ordered != tuple(move.segment_id for move in self.moves)
                    or len(set(ordered)) != len(ordered)):
                raise ValueError("explicit migration batches must partition moves in plan order")

    @property
    def moved_segments(self) -> int:
        return len(self.moves)

    @property
    def estimated_migration_writes(self) -> int:
        return sum(move.estimated_live_pages for move in self.moves)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "policy": self.policy,
            "moved_segments": self.moved_segments,
            "estimated_migration_writes": self.estimated_migration_writes,
            "moves": [move.to_dict() for move in self.moves],
            "diagnostics": dict(self.diagnostics),
        }
        if self.execution_batches is not None:
            result["execution_batches"] = [list(batch) for batch in self.execution_batches]
        return result
