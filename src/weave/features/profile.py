#!/usr/bin/env python3
"""Segment feature vectors, YAML persistence, and batch extraction."""
from __future__ import annotations
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROFILE_SCHEMA = "wasp-profile-v3"
NORMALIZER = "touched-page-4k-v1"

# BIT coordinates use either a Segment's own written-block count or seconds.
# Conversion depends on the Segment's write rate, so write-distance similarity
# and wall-clock lifespan similarity are distinct comparisons.
LIFECYCLE_COORDINATE_OWN_WRITE = "own_write"
# Historical ``wall_clock`` artifacts use own-write BIT divided by the
# Segment's average write rate.  Keep that stable name for the approximation
# and add the timestamp-derived coordinate explicitly.
LIFECYCLE_COORDINATE_WALL_CLOCK = "wall_clock"
LIFECYCLE_COORDINATE_REAL_WALL_CLOCK = "real_wall_clock"
LIFECYCLE_COORDINATES = (
    LIFECYCLE_COORDINATE_OWN_WRITE,
    LIFECYCLE_COORDINATE_WALL_CLOCK,
    LIFECYCLE_COORDINATE_REAL_WALL_CLOCK,
)


@dataclass
class SegmentProfile:
    """Feature values and preprocessing metadata for one Segment."""

    segment_id: str = ""

    # Write intensity.
    total_writes: int = 0
    write_blocks: int = 0
    time_span_seconds: float = 0.0
    write_rate: float = 0.0
    read_write_ratio: float = 0.0
    burst_factor: float = 0.0

    # Spatial access features.
    avg_request_size_blocks: float = 0.0
    sequential_ratio: float = 0.0
    lba_span_blocks: int = 0

    # Temporal features: per-window write counts.
    window_size_seconds: int = 3600
    write_counts_per_window: List[int] = field(default_factory=list)
    # Equal array lengths do not imply equal time ranges; retain the origin.
    window_base_ts: float = 0.0
    analysis_time_start: str = ""
    analysis_time_end: str = ""

    # WSS
    unique_vbas_est: int = 0

    # BIT
    bit_quantiles: int = 500
    bit_invalidation_times: List[int] = field(default_factory=list)
    bit_cdf_probs: List[float] = field(default_factory=list)
    # Fixed-length BIT fingerprint using equal-frequency bucket means.
    bit_decile_buckets: int = 10
    bit_decile_means: List[float] = field(default_factory=list)
    # Timestamp-derived overwrite intervals. Offline v3 profiles may omit it;
    # the online profiler fills it when real wall-clock samples are available.
    real_wall_clock_bit_decile_means: List[float] = field(default_factory=list)

    # First and last request timestamps in absolute seconds.
    # Overlap determines whether merged Segments are active concurrently.
    active_first_ts: float = 0.0
    active_last_ts: float = 0.0

    # Preprocessing metadata.
    source_temp: str = ""
    block_size_bytes: int = 4096
    chunk_size_blocks: int = 256
    profile_schema_version: str = PROFILE_SCHEMA
    normalizer_version: str = NORMALIZER
    # 4 KiB v3 trace-WSS prefill contract.  The file name is relative to the
    # source temp directory so a preprocessed volume remains relocatable.
    prefill_index_file: str = ""
    prefill_index_sha256: str = ""
    prefill_extent_count: int = 0
    analysis_stream_sha256: str = ""
    source_temp_sha256: str = ""

    def __post_init__(self) -> None:
        if (
            self.block_size_bytes != 4096
            or self.chunk_size_blocks != 256
            or self.profile_schema_version != PROFILE_SCHEMA
            or self.normalizer_version != NORMALIZER
        ):
            raise ValueError(
                "SegmentProfile requires the canonical 4 KiB/1 MiB "
                "preprocessing contract"
            )

    def bit_decile_means_in(
        self,
        coordinate: str = LIFECYCLE_COORDINATE_OWN_WRITE,
    ) -> List[float]:
        """Return the BIT fingerprint in the requested lifespan coordinate.

        own_write counts blocks written by this Segment between overwrites,
        independently of placement. wall_clock divides those distances by the
        Segment's average write rate to approximate elapsed seconds. A missing
        write rate is an error rather than a reason to mix coordinate systems.
        """
        if coordinate == LIFECYCLE_COORDINATE_OWN_WRITE:
            return list(self.bit_decile_means)
        if coordinate == LIFECYCLE_COORDINATE_REAL_WALL_CLOCK:
            if len(self.real_wall_clock_bit_decile_means) != self.bit_decile_buckets:
                raise ValueError(
                    f"segment {self.segment_id!r} lacks timestamp-derived "
                    "wall-clock lifecycle samples"
                )
            return list(self.real_wall_clock_bit_decile_means)
        if coordinate != LIFECYCLE_COORDINATE_WALL_CLOCK:
            raise ValueError(
                f"unsupported lifecycle coordinate {coordinate!r}; "
                f"choose from {list(LIFECYCLE_COORDINATES)}"
            )
        if not self.write_rate > 0.0:
            raise ValueError(
                f"segment {self.segment_id!r} has write_rate="
                f"{self.write_rate}; wall-clock lifecycle coordinate needs a "
                "positive write rate"
            )
        return [value / self.write_rate for value in self.bit_decile_means]

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "total_writes": self.total_writes,
            "write_blocks": self.write_blocks,
            "time_span_seconds": self.time_span_seconds,
            "write_rate": self.write_rate,
            "read_write_ratio": self.read_write_ratio,
            "burst_factor": self.burst_factor,
            "avg_request_size_blocks": self.avg_request_size_blocks,
            "sequential_ratio": self.sequential_ratio,
            "lba_span_blocks": self.lba_span_blocks,
            "unique_vbas_est": self.unique_vbas_est,
            "window_size_seconds": self.window_size_seconds,
            "write_counts_per_window": self.write_counts_per_window,
            "window_base_ts": self.window_base_ts,
            "analysis_time_start": self.analysis_time_start,
            "analysis_time_end": self.analysis_time_end,
            "bit_quantiles": self.bit_quantiles,
            "bit_invalidation_times": self.bit_invalidation_times,
            "bit_cdf_probs": self.bit_cdf_probs,
            "bit_decile_buckets": self.bit_decile_buckets,
            "bit_decile_means": self.bit_decile_means,
            "real_wall_clock_bit_decile_means": (
                self.real_wall_clock_bit_decile_means
            ),
            "active_first_ts": self.active_first_ts,
            "active_last_ts": self.active_last_ts,
            "source_temp": self.source_temp,
            "block_size_bytes": self.block_size_bytes,
            "chunk_size_blocks": self.chunk_size_blocks,
            "profile_schema_version": self.profile_schema_version,
            "normalizer_version": self.normalizer_version,
            "prefill_index_file": self.prefill_index_file,
            "prefill_index_sha256": self.prefill_index_sha256,
            "prefill_extent_count": self.prefill_extent_count,
            "analysis_stream_sha256": self.analysis_stream_sha256,
            "source_temp_sha256": self.source_temp_sha256,
        }
        required_zero_fields = {
            "total_writes",
            "write_blocks",
            "prefill_extent_count",
        }
        return {k: v for k, v in d.items() if v not in (None, "", [], 0.0)
                or k in required_zero_fields}

    @classmethod
    def from_dict(cls, seg_id: str, d: Dict[str, Any]) -> "SegmentProfile":
        block_size_bytes = d.get("block_size_bytes", 4096)
        chunk_size_blocks = d.get("chunk_size_blocks", 256)
        profile_schema = d.get("profile_schema_version", PROFILE_SCHEMA)
        normalizer = d.get("normalizer_version", NORMALIZER)
        if (
            block_size_bytes != 4096
            or chunk_size_blocks != 256
            or profile_schema != PROFILE_SCHEMA
            or normalizer != NORMALIZER
        ):
            raise ValueError(
                f"segment {seg_id} uses an unsupported profile contract"
            )
        return cls(
            segment_id=seg_id,
            total_writes=d.get("total_writes", 0),
            write_blocks=d.get("write_blocks", 0),
            time_span_seconds=d.get("time_span_seconds", 0.0),
            write_rate=d.get("write_rate", 0.0),
            read_write_ratio=d.get("read_write_ratio", 0.0),
            burst_factor=d.get("burst_factor", 0.0),
            avg_request_size_blocks=d.get("avg_request_size_blocks", 0.0),
            sequential_ratio=d.get("sequential_ratio", 0.0),
            lba_span_blocks=d.get("lba_span_blocks", 0),
            window_size_seconds=d.get("window_size_seconds", 3600),
            write_counts_per_window=d.get("write_counts_per_window", []),
            window_base_ts=d.get("window_base_ts", 0.0),
            analysis_time_start=d.get("analysis_time_start", ""),
            analysis_time_end=d.get("analysis_time_end", ""),
            unique_vbas_est=d.get("unique_vbas_est", 0),
            bit_quantiles=d.get("bit_quantiles", 500),
            bit_invalidation_times=d.get("bit_invalidation_times", []),
            bit_cdf_probs=d.get("bit_cdf_probs", []),
            bit_decile_buckets=d.get("bit_decile_buckets", 10),
            bit_decile_means=d.get("bit_decile_means", []),
            real_wall_clock_bit_decile_means=d.get(
                "real_wall_clock_bit_decile_means", []
            ),
            active_first_ts=d.get("active_first_ts", 0.0),
            active_last_ts=d.get("active_last_ts", 0.0),
            source_temp=d.get("source_temp", ""),
            block_size_bytes=block_size_bytes,
            chunk_size_blocks=chunk_size_blocks,
            profile_schema_version=profile_schema,
            normalizer_version=normalizer,
            prefill_index_file=d.get("prefill_index_file", ""),
            prefill_index_sha256=d.get("prefill_index_sha256", ""),
            prefill_extent_count=d.get("prefill_extent_count", 0),
            analysis_stream_sha256=d.get("analysis_stream_sha256", ""),
            source_temp_sha256=d.get("source_temp_sha256", ""),
        )

    def time_overlap_ratio(self, other: "SegmentProfile") -> float:
        """Return active-window overlap relative to the shorter active span.

        Segments with disjoint windows do not interleave when merged by their
        request timestamps. Missing timestamps conservatively yield zero.
        """
        a0, a1 = self.active_first_ts, self.active_last_ts
        b0, b1 = other.active_first_ts, other.active_last_ts
        if not (a1 > a0 and b1 > b0):
            return 0.0
        overlap = min(a1, b1) - max(a0, b0)
        if overlap <= 0.0:
            return 0.0
        shorter = min(a1 - a0, b1 - b0)
        return overlap / shorter if shorter > 0.0 else 0.0


def save_profile_yaml(
    profiles: List[SegmentProfile],
    output_path: Path | str,
) -> None:
    """Write Segment profiles to one YAML file, keyed by segment_id."""
    contracts = {
        (
            profile.profile_schema_version,
            profile.normalizer_version,
            profile.block_size_bytes,
            profile.chunk_size_blocks,
        )
        for profile in profiles
    }
    if len(contracts) > 1:
        raise ValueError("A profile.yaml file cannot mix preprocessing contracts")
    if profiles:
        profile = profiles[0]
        data = {
            "schema_version": profile.profile_schema_version,
            "normalizer_version": profile.normalizer_version,
            "block_size_bytes": profile.block_size_bytes,
            "chunk_size_blocks": profile.chunk_size_blocks,
            "segments": {
                item.segment_id: item.to_dict()
                for item in profiles
            },
        }
    else:
        data = {
            "schema_version": PROFILE_SCHEMA,
            "normalizer_version": NORMALIZER,
            "block_size_bytes": 4096,
            "chunk_size_blocks": 256,
            "segments": {},
        }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Replace atomically so interrupted workers cannot leave a partial YAML file.
    temporary_path = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.tmp"
    )
    try:
        with open(temporary_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True,
                           sort_keys=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()




def load_profile_yaml(profile_path: Path | str) -> Dict[str, SegmentProfile]:
    """Read profile.yaml and return SegmentProfile objects keyed by Segment ID."""
    profile_path = Path(profile_path)
    if not profile_path.exists():
        return {}
    with open(profile_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"profile root must be a mapping: {profile_path}")
    segments = data.get("segments", {})
    if not isinstance(segments, dict):
        raise ValueError(f"profile segments must be a mapping: {profile_path}")
    profiles = {
        k: SegmentProfile.from_dict(k, v)
        for k, v in segments.items()
    }
    for profile in profiles.values():
        for field_name in (
            "profile_schema_version",
            "normalizer_version",
            "block_size_bytes",
            "chunk_size_blocks",
        ):
            top_level_value = data.get(field_name.replace(
                "profile_schema_version", "schema_version"
            ))
            if (
                top_level_value is not None
                and getattr(profile, field_name) != top_level_value
            ):
                raise ValueError(
                    f"profile contract mismatch for {profile.segment_id}: "
                    f"{field_name}"
                )
    return profiles




def get_profile_for_volume(volume_dir: Path | str) -> Dict[str, SegmentProfile]:
    """Load profiles from a volume's preprocessed directory."""
    return load_profile_yaml(Path(volume_dir) / "profile.yaml")


# ============================================================================
# Batch extraction from preprocessed trace files.
# ============================================================================



def find_segment_temp_files(preprocessed_dir: Path | str) -> Dict[Path, List[Path]]:
    """
    Return preprocessed Segment trace files grouped by volume directory.
    Each volume directory contains seg_*.tmp files and an optional profile.yaml.
    """
    root = Path(preprocessed_dir)
    result: Dict[Path, List[Path]] = {}
    for volume_dir in sorted(root.iterdir()):
        if not volume_dir.is_dir():
            continue
        temps = sorted(volume_dir.glob("seg_*.tmp"))
        if temps:
            result[volume_dir] = temps
    return result




def batch_extract_profiles(
    preprocessed_dir: Path | str,
    *,
    window_seconds: int = 3600,
    bit_quantiles: int = 500,
    bit_decile_buckets: int = 10,
    chunk_size_blocks: Optional[int] = None,
    time_start: Optional[str] = None,
    time_end: Optional[str] = None,
) -> Dict[Path, List[SegmentProfile]]:
    """
    Extract Segment profiles for each volume in the preprocessed directory.
    Return lists of SegmentProfile objects keyed by volume directory.
    """
    vol_temps = find_segment_temp_files(preprocessed_dir)
    all_profiles: Dict[Path, List[SegmentProfile]] = {}

    from weave.features.extractor import extract_segment_profile  # Avoid circular imports.

    for vol_dir, temp_list in vol_temps.items():
        profiles = []
        for tmp in temp_list:
            print(f"  Extracting {tmp.name} ...")
            profile = extract_segment_profile(
                tmp, window_seconds=window_seconds,
                bit_quantiles=bit_quantiles,
                bit_decile_buckets=bit_decile_buckets,
                chunk_size_blocks=chunk_size_blocks,
                time_start=time_start, time_end=time_end,
            )
            profiles.append(profile)

        yaml_path = vol_dir / "profile.yaml"
        save_profile_yaml(profiles, yaml_path)
        print(f"  -> {yaml_path} ({len(profiles)} Segments)")
        all_profiles[vol_dir] = profiles

    return all_profiles
