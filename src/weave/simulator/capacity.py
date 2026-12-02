"""Derive simulator capacity from exact 4 KiB profile WSS."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

from weave.features.profile import NORMALIZER, PROFILE_SCHEMA, SegmentProfile, get_profile_for_volume
from weave.trace.sources import LOGICAL_BLOCK_SIZE_BYTES, LOGICAL_CHUNK_SIZE_BLOCKS, TempFileSource
from weave.simulator.config import SimulatorConfig


GC_TRIGGER_RATIO_DENOMINATOR = 1000


def capacity_frontier_budget(config: SimulatorConfig) -> int:
    """Return the frontier count reserved by the native capacity contract.

    Fixed policies reserve their actual ``open_segments``.  Adaptive policies
    reserve their explicit maximum without changing the meaning of the legacy
    configuration field or pre-opening dummy frontiers.
    """

    placement = config.internal_placement.replace("-", "_")
    if placement in {"minos"}:
        if config.max_open_segments is None:
            raise ValueError(f"{placement} requires max_open_segments")
        return config.max_open_segments
    return config.open_segments


@dataclass(frozen=True)
class SSDCapacityContract:
    """Physical C, executable live E, planned live P and nominal quota Q.

    All capacities are integer 4 KiB pages. Nominal allocation is deliberately
    independent of physical live data: overcommit does not enlarge the FTL.
    """

    physical_pages: int
    execution_pages: int
    planned_pages: int
    nominal_pages: int
    segment_size_blocks: int = 0
    open_segments: int = 0
    gc_trigger_free_segments: int = 0

    def __post_init__(self) -> None:
        values = (self.physical_pages, self.execution_pages,
                  self.planned_pages, self.nominal_pages)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError("capacity limits must be integer 4 KiB pages")
        if not 0 < self.planned_pages <= self.execution_pages <= self.physical_pages:
            raise ValueError("capacity contract requires 0 < P <= E <= C")
        if self.nominal_pages <= 0:
            raise ValueError("nominal allocation quota Q must be positive")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def resolve_capacity_contract(
    config: SimulatorConfig,
    *,
    physical_capacity_blocks: int | None = None,
    planned_live_data_capacity_blocks: int | None = None,
    nominal_allocation_capacity_blocks: int | None = None,
) -> SSDCapacityContract:
    """Resolve the fixed geometry using the existing C++ GC reserve contract.

    The threshold resolver is also used when sizing static replay. Tests compare
    this query against the native simulator, including non-default GC/open units.
    """

    if physical_capacity_blocks is not None:
        config = replace(config, physical_capacity_blocks=physical_capacity_blocks)
    config.validate()
    physical = config.physical_capacity_blocks
    if physical is None:
        raise ValueError("capacity contract requires fixed physical geometry")
    total_segments = physical // config.segment_size_blocks
    if total_segments >= (1 << 32) - 1:
        raise ValueError("total_segments must fit the native uint32 geometry")
    frontier_budget = capacity_frontier_budget(config)
    if frontier_budget >= total_segments:
        raise ValueError("frontier budget must be smaller than total_segments")
    trigger = _resolve_gc_trigger_free_segments(
        total_segments=total_segments,
        open_segments=frontier_budget,
        segment_size=config.segment_size_blocks,
        configured_threshold=config.gc_trigger_free_segments,
    )
    if frontier_budget + trigger >= total_segments:
        raise ValueError("geometry requires frontier budget + GC reserve + one data segment")
    execution = physical - (frontier_budget + trigger) * config.segment_size_blocks
    return SSDCapacityContract(
        physical_pages=physical,
        execution_pages=execution,
        planned_pages=(execution if planned_live_data_capacity_blocks is None
                       else planned_live_data_capacity_blocks),
        nominal_pages=(physical if nominal_allocation_capacity_blocks is None
                       else nominal_allocation_capacity_blocks),
        segment_size_blocks=config.segment_size_blocks,
        # This capacity-contract field predates adaptive policies.  It records
        # the number of frontiers reserved by E, not the number currently open.
        open_segments=frontier_budget,
        gc_trigger_free_segments=trigger,
    )


def compute_gc_trigger_free_segments(
    total_segments: int,
    open_segments: int,
    segment_size: int,
) -> int:
    """Return the default free-segment threshold used by the simulator."""

    if total_segments <= 0:
        raise ValueError("total_segments must be positive")
    if open_segments <= 0:
        raise ValueError("open_segments must be positive")
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")
    ratio_threshold = (
        total_segments + GC_TRIGGER_RATIO_DENOMINATOR - 1
    ) // GC_TRIGGER_RATIO_DENOMINATOR
    reopen_floor = max(
        open_segments,
        min(open_segments, segment_size) + 1,
    )
    return max(ratio_threshold, reopen_floor)


def _resolve_gc_trigger_free_segments(
    *,
    total_segments: int,
    open_segments: int,
    segment_size: int,
    configured_threshold: int | None,
) -> int:
    minimum = max(
        open_segments,
        min(open_segments, segment_size) + 1,
    )
    if configured_threshold is None:
        return compute_gc_trigger_free_segments(
            total_segments,
            open_segments,
            segment_size,
        )
    if configured_threshold < minimum:
        raise ValueError(
            "gc_trigger_free_segments must be at least "
            f"{minimum} for this geometry"
        )
    return configured_threshold


def compute_profile_wss(
    sources: Sequence[TempFileSource],
    *,
    expected_time_start: str | None = None,
    expected_time_end: str | None = None,
    profile_overrides: Mapping[str, SegmentProfile] | None = None,
) -> int | None:
    """Sum exact profile WSS after validating geometry and time window."""

    if (expected_time_start is None) != (expected_time_end is None):
        raise ValueError(
            "expected_time_start and expected_time_end must be set together"
        )
    if not sources:
        return None

    total_wss = 0
    for source in sources:
        if not isinstance(source, TempFileSource):
            return None
        block_size, chunk_size = source.format_contract()
        if (
            block_size != LOGICAL_BLOCK_SIZE_BYTES
            or chunk_size != LOGICAL_CHUNK_SIZE_BLOCKS
        ):
            raise ValueError(
                f"unsupported temp geometry: {source.temp_path}"
            )

        temp_path = Path(source.temp_path).resolve()
        profile = (
            profile_overrides.get(str(temp_path))
            if profile_overrides is not None
            else None
        )
        if profile is None:
            volume_dir = temp_path.parent
            profile_path = volume_dir / "profile.yaml"
            if not profile_path.is_file():
                return None
            segment_id = temp_path.stem.replace("seg_", "")
            profile = get_profile_for_volume(volume_dir).get(segment_id)
        if profile is None:
            return None
        if (
            profile.profile_schema_version != PROFILE_SCHEMA
            or profile.normalizer_version != NORMALIZER
            or profile.block_size_bytes != LOGICAL_BLOCK_SIZE_BYTES
            or profile.chunk_size_blocks != LOGICAL_CHUNK_SIZE_BLOCKS
        ):
            raise ValueError(
                f"profile/temp contract mismatch: {source.temp_path}"
            )
        if expected_time_start is not None and (
            profile.analysis_time_start != expected_time_start
            or profile.analysis_time_end != expected_time_end
        ):
            raise ValueError(
                "profile analysis window does not match simulation window: "
                f"{source.temp_path}"
            )
        if profile.unique_vbas_est < 0:
            raise ValueError(
                f"profile WSS must be non-negative: {source.temp_path}"
            )
        total_wss += int(profile.unique_vbas_est)
    return total_wss


def compute_ssd_capacity(
    sources: Sequence[TempFileSource],
    *,
    segment_size: int = 1024,
    open_segments: int = 1,
    op_ratio: float = 0.2,
    expected_time_start: str | None = None,
    expected_time_end: str | None = None,
    gc_trigger_free_segments: int | None = None,
    profile_overrides: Mapping[str, SegmentProfile] | None = None,
) -> int | None:
    """Return the smallest segment-aligned physical capacity for the workload."""

    if segment_size <= 0:
        raise ValueError("segment_size must be positive")
    if open_segments <= 0:
        raise ValueError("open_segments must be positive")
    if not math.isfinite(op_ratio) or not 0 <= op_ratio < 1:
        raise ValueError("op_ratio must satisfy 0 <= op_ratio < 1")
    if (
        gc_trigger_free_segments is not None
        and gc_trigger_free_segments <= 0
    ):
        raise ValueError("gc_trigger_free_segments must be positive")

    total_wss = compute_profile_wss(
        sources,
        expected_time_start=expected_time_start,
        expected_time_end=expected_time_end,
        profile_overrides=profile_overrides,
    )
    if total_wss is None:
        return None

    return compute_capacity_from_wss(
        total_wss,
        segment_size=segment_size,
        open_segments=open_segments,
        op_ratio=op_ratio,
        gc_trigger_free_segments=gc_trigger_free_segments,
    )


def compute_capacity_from_wss(
    total_wss: int,
    *,
    segment_size: int = 1024,
    open_segments: int = 1,
    op_ratio: float = 0.2,
    gc_trigger_free_segments: int | None = None,
) -> int:
    """Resolve physical capacity when the validated WSS is already in memory."""

    if total_wss < 0:
        raise ValueError("total_wss must be non-negative")
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")
    if open_segments <= 0:
        raise ValueError("open_segments must be positive")
    if not math.isfinite(op_ratio) or not 0 <= op_ratio < 1:
        raise ValueError("op_ratio must satisfy 0 <= op_ratio < 1")
    if (
        gc_trigger_free_segments is not None
        and gc_trigger_free_segments <= 0
    ):
        raise ValueError("gc_trigger_free_segments must be positive")

    user_capacity = math.ceil(total_wss / (1.0 - op_ratio))
    op_segments = (
        user_capacity + open_segments * segment_size + segment_size - 1
    ) // segment_size
    data_segments = max(
        1,
        (total_wss + segment_size - 1) // segment_size,
    )
    total_segments = max(op_segments, open_segments + data_segments + 1)

    while True:
        trigger_segments = _resolve_gc_trigger_free_segments(
            total_segments=total_segments,
            open_segments=open_segments,
            segment_size=segment_size,
            configured_threshold=gc_trigger_free_segments,
        )
        required = max(
            op_segments,
            open_segments + trigger_segments + data_segments,
        )
        if required <= total_segments:
            return total_segments * segment_size
        total_segments = required
