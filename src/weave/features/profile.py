#!/usr/bin/env python3
"""SegmentProfile 特征向量 + YAML 持久化 + 批量提取。"""
from __future__ import annotations
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROFILE_SCHEMA = "wasp-profile-v3"
NORMALIZER = "touched-page-4k-v1"

# 生命周期坐标：BIT 指纹的横轴单位。`own_write` 为该分段自身写入块数（extractor
# 原始计量），`wall_clock` 为秒。两者互为线性换算，但换算因子是分段相关的自身
# 写速率，因此分别回答“内禀覆盖距离是否相似”和“墙上失效时间是否相似”。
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
    """单个分段的全量特征。"""

    segment_id: str = ""

    # 强度类
    total_writes: int = 0
    write_blocks: int = 0
    time_span_seconds: float = 0.0
    write_rate: float = 0.0
    read_write_ratio: float = 0.0
    burst_factor: float = 0.0

    # 空间类
    avg_request_size_blocks: float = 0.0
    sequential_ratio: float = 0.0
    lba_span_blocks: int = 0

    # 时间类（窗口写计数）
    window_size_seconds: int = 3600
    write_counts_per_window: List[int] = field(default_factory=list)
    # 窗口数组的全局对齐契约；相同长度不代表相同时间区间。
    window_base_ts: float = 0.0
    analysis_time_start: str = ""
    analysis_time_end: str = ""

    # WSS
    unique_vbas_est: int = 0

    # BIT
    bit_quantiles: int = 500
    bit_invalidation_times: List[int] = field(default_factory=list)
    bit_cdf_probs: List[float] = field(default_factory=list)
    # BIT 分布定长指纹：等频分桶均值，供同质 BIT 聚类按尺度比较
    bit_decile_buckets: int = 10
    bit_decile_means: List[float] = field(default_factory=list)
    # Timestamp-derived overwrite intervals. Offline v3 profiles may omit it;
    # the online profiler fills it when real wall-clock samples are available.
    real_wall_clock_bit_decile_means: List[float] = field(default_factory=list)

    # 活跃时间窗诊断：段在 trace 中首/末请求的真实墙上时间戳（绝对，秒）
    # 用于共置/同质聚类实验前判断候选段时间窗是否重叠，避免时间错开导致的假阴性
    active_first_ts: float = 0.0
    active_last_ts: float = 0.0

    # 元数据（方便追溯）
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
        """按指定生命周期坐标返回 BIT 指纹。

        `own_write` 是 extractor 的原始计量：两次覆盖写之间**该分段自己**写了
        多少块。它与共置无关，并把墙上写速率从覆盖模式中解耦；按 GLOSSARY 的
        “内禀 BIT”定义，可直接比较不同分段的自身写量失效距离。

        `wall_clock` 除以自身平均写速率换算成秒，回答墙上失效时间是否相似；它会
        同时包含覆盖模式与该分段的写入强度。写速率不可用时 fail-fast，不静默退回
        自身写坐标，否则两种问题的结果会被混进同一批实验。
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
        """与另一段活跃时间窗的重叠比例（相对较短段的活跃跨度）。

        共置/同质聚类实验前的体检指标：物理流由 merge 按真实 timestamp 交错，
        若两段时间窗错开（返回 ≈0），合成流里几乎不交错 → 放置/共置影响消失，
        此时不应将这对段用于验证共置效应，否则会得到假阴性（见 wasp-pipeline.impl §3.7）。
        缺失时间戳（任一段窗为空）时保守返回 0.0。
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
    """将多段 profile 写入单个 YAML，键为 segment_id。"""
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
        raise ValueError("一个 profile.yaml 不能混合不同的数据契约")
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
    # Worker 可能在写 profile 时被中断；同目录原子替换避免续跑读到半个 YAML。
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
    """读取 profile.yaml，返回 {segment_id: SegmentProfile}。"""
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
    """从 volume preprocessed 目录加载 profile。"""
    return load_profile_yaml(Path(volume_dir) / "profile.yaml")


# ============================================================================
# 批量提取：preprocessed 目录下所有 temp 文件
# ============================================================================



def find_segment_temp_files(preprocessed_dir: Path | str) -> Dict[Path, List[Path]]:
    """
    扫描 preprocessed 目录，返回 {volume_dir: [seg_temp_paths]}。
    每个 volume 子目录包含 seg_*.tmp 和可选的 profile.yaml。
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
    批量提取 preprocessed 目录下所有 Volume 的所有分段特征。
    返回 {volume_dir: [SegmentProfile, ...]}。
    """
    vol_temps = find_segment_temp_files(preprocessed_dir)
    all_profiles: Dict[Path, List[SegmentProfile]] = {}

    from weave.features.extractor import extract_segment_profile  # 惰性导入避免循环依赖

    for vol_dir, temp_list in vol_temps.items():
        profiles = []
        for tmp in temp_list:
            print(f"  提取 {tmp.name} ...")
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
        print(f"  → {yaml_path} ({len(profiles)} 段)")
        all_profiles[vol_dir] = profiles

    return all_profiles
