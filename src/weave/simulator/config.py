"""Validated configuration for the single supported SSD simulator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_SIMULATOR_BINARY = (
    Path(__file__).resolve().parent / "cpp" / "build" / "ssd_simulator"
)
LOGICAL_BLOCK_SIZE_BYTES = 4096
INTERNAL_PLACEMENTS = frozenset({
    "round_robin",
    "hash_based",
    "sepgc",
    "sepbit",
    "minos",
})


@dataclass(frozen=True)
class SimulatorConfig:
    """Device geometry and SSD-internal policies for one simulation."""

    binary: Path = DEFAULT_SIMULATOR_BINARY
    internal_placement: str = "round_robin"
    gc_policy: str = "cost_benefit"
    segment_size_blocks: int = 1024
    open_segments: int = 1
    max_open_segments: int | None = None
    policy_config: Path | None = None
    physical_capacity_blocks: int | None = None
    gc_trigger_free_segments: int | None = None
    vba_estimate: int | None = None
    debug: bool = False

    def validate(self) -> "SimulatorConfig":
        placement = self.internal_placement.replace("-", "_")
        if placement not in INTERNAL_PLACEMENTS:
            raise ValueError(
                f"unsupported internal_placement: "
                f"{self.internal_placement}"
            )
        if self.segment_size_blocks <= 0:
            raise ValueError("segment_size_blocks must be positive")
        if self.open_segments <= 0:
            raise ValueError("open_segments must be positive")
        if placement == "sepgc" and self.open_segments != 2:
            raise ValueError("sepgc requires open_segments=2")
        if placement == "sepbit" and self.open_segments != 6:
            raise ValueError("sepbit requires open_segments=6")
        if placement == "minos":
            required_frontiers = 6
            if self.max_open_segments != required_frontiers:
                raise ValueError(
                    f"{placement} requires max_open_segments={required_frontiers}"
                )
            if self.gc_policy.replace("-", "_") != "native":
                raise ValueError(f"{placement} requires gc_policy='native'")
            if self.policy_config is None:
                raise ValueError(f"{placement} requires policy_config")
        elif self.max_open_segments is not None or self.policy_config is not None:
            raise ValueError("adaptive policy arguments require internal_placement='minos'")
        if placement != "minos" and self.gc_policy.replace("-", "_") not in {
            "greedy", "fifo", "cost_benefit"
        }:
            raise ValueError("unsupported GC policy for fixed-stream placement")
        if self.physical_capacity_blocks is not None:
            if self.physical_capacity_blocks <= 0:
                raise ValueError("physical_capacity_blocks must be positive")
            if self.physical_capacity_blocks % self.segment_size_blocks:
                raise ValueError(
                    "physical_capacity_blocks must be a segment multiple"
                )
        if (
            self.gc_trigger_free_segments is not None
            and self.gc_trigger_free_segments <= 0
        ):
            raise ValueError("gc_trigger_free_segments must be positive")
        if self.vba_estimate is not None and self.vba_estimate <= 0:
            raise ValueError("vba_estimate must be positive")
        return self


def internal_policy_arguments(config: SimulatorConfig) -> list[str]:
    """Return native frontier/config arguments without changing fixed-stream meaning."""

    placement = config.internal_placement.replace("-", "_")
    if placement == "minos":
        assert config.max_open_segments is not None
        assert config.policy_config is not None
        arguments = [
            "--max-open-segments", str(config.max_open_segments),
            "--policy-config", str(config.policy_config),
        ]
        return arguments
    return ["--open-segments", str(config.open_segments)]
