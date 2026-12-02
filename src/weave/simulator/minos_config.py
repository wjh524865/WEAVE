"""MINOS policy configuration for the simulator."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

MINOS_SCHEMA = "wasp-minos-policy-v1"
MINOS_SOURCE_SHA256 = "3358ba57611a4518b74eeb7de51b7cc5f71a498dbb23cabfe8199c7e2ea13cdf"

@dataclass(frozen=True)
class MinosPolicyConfig:
    user_virtual_streams: int = 12
    gc_virtual_streams: int = 4
    physical_streams: int = 6
    recluster_segment_writes: int = 8
    victim_policy: str = "cost_benefit"
    source_sha256: str = MINOS_SOURCE_SHA256

    def validate(self) -> None:
        if self.source_sha256 != MINOS_SOURCE_SHA256:
            raise ValueError("MINOS source_sha256 must match the supplied paper")
        if (self.user_virtual_streams, self.gc_virtual_streams) != (12, 4):
            raise ValueError("MINOS requires the paper's 12 user and 4 GC virtual streams")
        if self.physical_streams != 6:
            raise ValueError("MINOS requires the paper's six physical streams")
        if self.recluster_segment_writes != 8:
            raise ValueError("MINOS requires the paper's eight-segment reclustering period")
        if self.victim_policy != "cost_benefit":
            raise ValueError("MINOS victim_policy must be cost_benefit")


def write_minos_policy_config(path: str | Path, config: MinosPolicyConfig) -> Path:
    config.validate()
    destination = Path(path)
    destination.write_text(
        f"{MINOS_SCHEMA}\n"
        f"source_sha256 {config.source_sha256}\n"
        f"user_virtual_streams {config.user_virtual_streams}\n"
        f"gc_virtual_streams {config.gc_virtual_streams}\n"
        f"physical_streams {config.physical_streams}\n"
        f"recluster_segment_writes {config.recluster_segment_writes}\n"
        f"victim_policy {config.victim_policy}\n",
        encoding="ascii",
    )
    return destination
