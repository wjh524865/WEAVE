"""High-level API for one SSD workload simulation."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping, MutableMapping, Sequence

from weave.features.profile import SegmentProfile
from weave.trace.sources import TempFileSource
from weave.simulator.address import StableDiskIdMap
from weave.simulator.capacity import compute_capacity_from_wss
from weave.simulator.config import SimulatorConfig
from weave.simulator.prefill import PreparedReplaySource, build_prepared_trace_wss_prefill_plan, prepare_replay_sources
from weave.simulator.replay import run_replay
from weave.simulator.result import SimulationResult


def simulate_temp_sources(
    sources: Sequence[TempFileSource],
    *,
    config: SimulatorConfig,
    time_start: str,
    time_end: str,
    op_ratio: float = 0.2,
    window_seconds: int = 3600,
    bit_quantiles: int = 500,
    emit_features: bool = False,
    profile_overrides: Mapping[str, SegmentProfile] | None = None,
    timing: MutableMapping[str, object] | None = None,
) -> SimulationResult:
    """Validate profiles, resolve capacity, and execute C++ file replay."""

    config.validate()
    if not sources:
        raise ValueError("simulation requires at least one temp source")
    if any(not isinstance(source, TempFileSource) for source in sources):
        raise TypeError("simulation accepts only TempFileSource inputs")
    if not time_start or not time_end:
        raise ValueError("time_start and time_end are required")
    prepared = prepare_replay_sources(
        sources,
        expected_time_start=time_start,
        expected_time_end=time_end,
        profile_overrides=profile_overrides,
    )
    return simulate_prepared_sources(
        prepared,
        config=config,
        time_start=time_start,
        time_end=time_end,
        op_ratio=op_ratio,
        window_seconds=window_seconds,
        bit_quantiles=bit_quantiles,
        emit_features=emit_features,
        timing=timing,
    )


def simulate_prepared_sources(
    sources: Sequence[PreparedReplaySource],
    *,
    config: SimulatorConfig,
    time_start: str,
    time_end: str,
    op_ratio: float = 0.2,
    window_seconds: int = 3600,
    bit_quantiles: int = 500,
    emit_features: bool = False,
    timing: MutableMapping[str, object] | None = None,
) -> SimulationResult:
    """Execute replay from metadata validated before strategy evaluation."""

    config.validate()
    if not sources:
        raise ValueError("simulation requires at least one prepared source")
    if not time_start or not time_end:
        raise ValueError("time_start and time_end are required")
    plan = build_prepared_trace_wss_prefill_plan(
        sources,
        disk_id_map=StableDiskIdMap(),
        expected_time_start=time_start,
        expected_time_end=time_end,
    )
    profile_wss = plan.total_unique_vbas
    capacity = config.physical_capacity_blocks
    if capacity is None:
        capacity = compute_capacity_from_wss(
            profile_wss,
            segment_size=config.segment_size_blocks,
            open_segments=config.open_segments,
            op_ratio=op_ratio,
            gc_trigger_free_segments=config.gc_trigger_free_segments,
        )
    vba_estimate = config.vba_estimate
    if vba_estimate is None:
        vba_estimate = max(1, profile_wss)
    elif vba_estimate != profile_wss:
        raise ValueError(
            f"vba_estimate={vba_estimate} does not match profile "
            f"WSS={profile_wss}"
        )
    resolved_config = replace(
        config,
        physical_capacity_blocks=capacity,
        vba_estimate=vba_estimate,
    )
    return run_replay(
        plan,
        config=resolved_config,
        time_start=time_start,
        time_end=time_end,
        window_seconds=window_seconds,
        bit_quantiles=bit_quantiles,
        emit_features=emit_features,
        timing=timing,
    )
