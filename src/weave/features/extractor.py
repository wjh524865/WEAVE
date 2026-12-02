#!/usr/bin/env python3
"""Online feature accumulation, BIT distributions, and Segment extraction."""
from __future__ import annotations
import hashlib, math, struct
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from weave.trace.sources import LOGICAL_BLOCK_SIZE_BYTES, LOGICAL_CHUNK_SIZE_BLOCKS, TempFileSource
from weave.features.profile import NORMALIZER, PROFILE_SCHEMA, SegmentProfile
from weave.features.prefill import AnalysisStreamFingerprint, PrefillExtent, prefill_index_path_for_temp, write_prefill_index

class HyperLogLog:
    """Compact HyperLogLog counter with 4096 registers by default."""

    def __init__(self, b: int = 12):
        self.m = 1 << b
        self.b = b
        self.registers = bytearray(self.m)
        self.alpha = 0.7213 / (1.0 + 1.079 / self.m)

    def add(self, value: int) -> None:
        h = struct.unpack('<Q', hashlib.sha1(
            str(value).encode()).digest()[:8])[0]
        idx = h & (self.m - 1)
        w = (h >> self.b) | (1 << (64 - self.b))
        leading = (w.bit_length() - (64 - self.b)) + 1
        if leading > self.registers[idx]:
            self.registers[idx] = min(leading, 255)

    def count(self) -> int:
        z = sum(2.0 ** -r for r in self.registers)
        raw = self.alpha * self.m * self.m / z
        # Small-range correction.
        if raw <= 2.5 * self.m:
            zeros = sum(1 for r in self.registers if r == 0)
            if zeros > 0:
                raw = self.m * math.log(self.m / zeros)
        elif raw > (1 << 32) / 30.0:
            raw = -(1 << 32) * math.log(1.0 - raw / (1 << 32))
        return int(raw)


# ============================================================================
# WindowCounter: write counts per time window and burst factor.
# ============================================================================

@dataclass
class WindowCounter:
    """
    Accumulate written blocks per window using a shared timestamp origin.
    A fixed num_windows gives every Segment an equally sized output array.
    """

    window_seconds: int = 3600
    base_ts: float | None = None
    num_windows: int = 0
    _counts: List[int] = field(default_factory=list)

    def __post_init__(self):
        if self.num_windows > 0:
            self._counts = [0] * self.num_windows

    def add(self, timestamp: datetime, blocks: int) -> None:
        if self.base_ts is None:
            raise ValueError("WindowCounter requires base_ts")
        idx = int((timestamp.timestamp() - self.base_ts) / self.window_seconds)
        if idx < 0 or (self.num_windows > 0 and idx >= self.num_windows):
            return
        while len(self._counts) <= idx:
            self._counts.append(0)
        self._counts[idx] += blocks

    def add_unix(self, ts: float, blocks: int) -> None:
        if self.base_ts is None:
            raise ValueError("WindowCounter requires base_ts")
        idx = int((ts - self.base_ts) / self.window_seconds)
        if idx < 0 or (self.num_windows > 0 and idx >= self.num_windows):
            return
        while len(self._counts) <= idx:
            self._counts.append(0)
        self._counts[idx] += blocks

    def counts(self) -> List[int]:
        return deepcopy(self._counts)

    def total(self) -> int:
        return sum(self._counts)

    def burst_factor(self) -> float:
        if len(self._counts) < 2:
            return 1.0
        mean = sum(self._counts) / len(self._counts)
        if mean == 0:
            return 1.0
        var = sum((c - mean) ** 2 for c in self._counts) / len(self._counts)
        return var / mean


# ============================================================================
# OnlineStats: spatial access features.
# ============================================================================

@dataclass
class OnlineStats:
    """Accumulate request sizes, sequential access ratio, and LBA span."""

    _count: int = 0
    _total_blocks: int = 0
    _sequential: int = 0
    _min_lba: int = 2**63
    _max_lba: int = -1
    _prev_lba_end: int | None = None

    def feed(self, lba: int, length: int) -> None:
        self._count += 1
        self._total_blocks += length
        if lba < self._min_lba:
            self._min_lba = lba
        if lba + length > self._max_lba:
            self._max_lba = lba + length
        if self._prev_lba_end is not None and lba == self._prev_lba_end:
            self._sequential += 1
        self._prev_lba_end = lba + length

    def avg_request_size(self) -> float:
        return self._total_blocks / max(self._count, 1)

    def sequential_ratio(self) -> float:
        return self._sequential / max(self._count - 1, 1)

    def lba_span(self) -> int:
        return max(0, self._max_lba - self._min_lba)

    def count(self) -> int:
        return self._count

    def total_blocks(self) -> int:
        return self._total_blocks


# ============================================================================
# BITCollector: per-Segment BIT distribution.
# ============================================================================

@dataclass
class BITCollector:
    """Track VBA write positions to compute BIT distributions and exact WSS."""

    invalidation_times: List[int] = field(default_factory=list)
    _last_access_by_disk: Dict[str, Dict[int, int]] = field(
        default_factory=dict
    )

    def feed(self, disk_id: str, lba: int, length: int, block_index: int) -> None:
        disk_accesses = self._last_access_by_disk.setdefault(disk_id, {})
        for off in range(length):
            logical_block = lba + off
            idx = block_index + off
            prev = disk_accesses.get(logical_block)
            if prev is not None:
                self.invalidation_times.append(idx - prev)
            disk_accesses[logical_block] = idx

    @property
    def unique_vbas(self) -> int:
        """Return exact WSS using the VBA keys already tracked for BIT."""
        return sum(
            len(disk_accesses)
            for disk_accesses in self._last_access_by_disk.values()
        )

    def iter_unique_extents(self) -> Iterator[PrefillExtent]:
        """Yield exact unique VBAs as sorted, maximally merged extents."""
        for disk_id in sorted(self._last_access_by_disk):
            previous_lba: int | None = None
            extent_start = 0
            extent_length = 0
            for lba in sorted(self._last_access_by_disk[disk_id]):
                if previous_lba is not None and lba == previous_lba + 1:
                    extent_length += 1
                else:
                    if previous_lba is not None:
                        yield PrefillExtent(
                            disk_id,
                            extent_start,
                            extent_length,
                        )
                    extent_start = lba
                    extent_length = 1
                previous_lba = lba
            if previous_lba is not None:
                yield PrefillExtent(disk_id, extent_start, extent_length)

    def bit_cdf(self, quantiles: int = 500) -> Tuple[List[int], List[float]]:
        """Return invalidation times and cumulative probabilities at quantiles."""
        if not self.invalidation_times:
            return [], []
        sorted_times = sorted(self.invalidation_times)
        n = len(sorted_times)
        points = min(quantiles, n)
        times: List[int] = []
        probs: List[float] = []
        for i in range(points):
            idx = int(i * (n - 1) / (points - 1)) if points > 1 else 0
            times.append(sorted_times[idx])
            probs.append((idx + 1) / n)
        return times, probs

    def bit_decile_means(self, buckets: int = 10) -> List[float]:
        """
        Return a fixed-length BIT fingerprint using equal-frequency buckets.

        Sorted bucket means form a deterministic, nondecreasing vector whose
        corresponding quantiles can be compared across Segments. BIT uses
        differences in the Segment's own write positions, independent of placement.
        """
        if not self.invalidation_times:
            return []
        s = sorted(self.invalidation_times)
        n = len(s)
        means: List[float] = []
        for i in range(buckets):
            lo = i * n // buckets
            hi = (i + 1) * n // buckets
            if hi > lo:
                means.append(sum(s[lo:hi]) / (hi - lo))
            else:
                # Fill empty buckets with the nearest value to keep a fixed length.
                means.append(float(s[min(lo, n - 1)]))
        return means



def extract_segment_profile(
    temp_path: Path | str,
    *,
    window_seconds: int = 3600,
    bit_quantiles: int = 500,
    bit_decile_buckets: int = 10,
    chunk_size_blocks: Optional[int] = None,
    time_start: Optional[str] = None,
    time_end: Optional[str] = None,
) -> SegmentProfile:
    """
    Extract features from one preprocessed trace file.

    time_start and time_end are ISO timestamps defining a shared analysis range.
    Requests outside that range are excluded from feature accumulation.
    """
    from datetime import datetime as dt

    t_start = dt.fromisoformat(time_start) if time_start else None
    t_end = dt.fromisoformat(time_end) if time_end else None
    base_ts = t_start.timestamp() if t_start else None
    num_windows = 0
    if t_start and t_end:
        num_windows = int((t_end - t_start).total_seconds() / window_seconds)

    source = TempFileSource(temp_path)
    block_size_bytes, source_chunk_size_blocks = source.format_contract()
    source_temp_sha256 = ""
    if (
        chunk_size_blocks is not None
        and chunk_size_blocks != source_chunk_size_blocks
    ):
        raise ValueError(
            f"chunk unit mismatch for {temp_path}: temp="
            f"{source_chunk_size_blocks} blocks, requested={chunk_size_blocks}"
        )
    resolved_chunk_size_blocks = (
        source_chunk_size_blocks
        if chunk_size_blocks is None else chunk_size_blocks
    )
    window = WindowCounter(window_seconds, base_ts=base_ts,
                           num_windows=num_windows) if base_ts else None
    stats = OnlineStats()
    bit = BITCollector()
    stream_fingerprint = AnalysisStreamFingerprint(block_size_bytes)

    min_ts: float | None = None
    max_ts: float = 0.0

    block_idx = 0
    for req in source:
        ts = req.timestamp.timestamp()
        if t_start and req.timestamp < t_start:
            continue
        if t_end and req.timestamp > t_end:
            continue

        if min_ts is None:
            min_ts = ts
        max_ts = ts

        if window:
            window.add(req.timestamp, req.length)
        stats.feed(req.lba, req.length)
        bit.feed(req.disk_id, req.lba, req.length, block_idx)
        stream_fingerprint.update(
            timestamp_iso=req.timestamp.isoformat(timespec="microseconds"),
            disk_id=req.disk_id,
            lba=req.lba,
            length=req.length,
            source_sequence=req.source_sequence,
            fragment_index=req.fragment_index,
        )

        block_idx += req.length

    time_span = (
        max(max_ts - min_ts, 1.0)
        if min_ts is not None
        else 1.0
    )
    times, probs = bit.bit_cdf(bit_quantiles)
    decile_means = bit.bit_decile_means(bit_decile_buckets)
    analysis_stream_sha256 = stream_fingerprint.hexdigest()
    if (
        block_size_bytes != LOGICAL_BLOCK_SIZE_BYTES
        or resolved_chunk_size_blocks != LOGICAL_CHUNK_SIZE_BLOCKS
    ):
        raise ValueError("feature extraction requires canonical 4 KiB temps")
    prefill_path = prefill_index_path_for_temp(temp_path)
    prefill_header, prefill_index_sha256 = write_prefill_index(
        prefill_path,
        bit.iter_unique_extents(),
        block_size_bytes=block_size_bytes,
        window_size_seconds=window_seconds,
        analysis_time_start=time_start or "",
        analysis_time_end=time_end or "",
        unique_vbas=bit.unique_vbas,
        analysis_stream_sha256=analysis_stream_sha256,
    )
    prefill_index_file = prefill_path.relative_to(
        Path(temp_path).parent
    ).as_posix()
    prefill_extent_count = prefill_header.extent_count

    return SegmentProfile(
        segment_id=Path(temp_path).stem.replace("seg_", ""),
        total_writes=stats.count(),
        write_blocks=stats.total_blocks(),
        time_span_seconds=time_span,
        write_rate=stats.total_blocks() / time_span,
        burst_factor=window.burst_factor() if window else 1.0,
        avg_request_size_blocks=stats.avg_request_size(),
        sequential_ratio=stats.sequential_ratio(),
        lba_span_blocks=stats.lba_span(),
        unique_vbas_est=bit.unique_vbas,
        window_size_seconds=window_seconds,
        write_counts_per_window=window.counts() if window else [],
        window_base_ts=base_ts or 0.0,
        analysis_time_start=time_start or "",
        analysis_time_end=time_end or "",
        bit_quantiles=bit_quantiles,
        bit_invalidation_times=times,
        bit_cdf_probs=probs,
        bit_decile_buckets=bit_decile_buckets,
        bit_decile_means=decile_means,
        active_first_ts=min_ts if min_ts is not None else 0.0,
        active_last_ts=max_ts,
        source_temp=str(Path(temp_path).resolve()),
        block_size_bytes=block_size_bytes,
        chunk_size_blocks=resolved_chunk_size_blocks,
        profile_schema_version=PROFILE_SCHEMA,
        normalizer_version=NORMALIZER,
        prefill_index_file=prefill_index_file,
        prefill_index_sha256=prefill_index_sha256,
        prefill_extent_count=prefill_extent_count,
        analysis_stream_sha256=analysis_stream_sha256,
        source_temp_sha256=source_temp_sha256,
    )


# ============================================================================
# extract_mixed_features: combined-workload features without SSD simulation.
# ============================================================================
