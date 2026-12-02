"""Sparse wall-clock-aligned host-write burst accounting."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Callable, Deque, Iterable, Mapping, Sequence


@dataclass
class _SegmentBuckets:
    completed: Deque[tuple[int, int]] = field(default_factory=deque)
    current_bucket: int | None = None
    current_write_blocks: int = 0


@dataclass(frozen=True)
class HostWriteBurstMetrics:
    """Aggregate host-write pressure over one complete lookback window."""

    bucket_count: int
    total_write_blocks: int
    mean_write_blocks: float
    max_write_blocks: int
    robust_peak_write_blocks: float
    max_to_mean_ratio: float
    robust_top_fraction: float


@dataclass(frozen=True)
class HostWriteBurstSnapshot:
    """Read-only decision-time view over complete aligned host-write buckets."""

    bucket_seconds: int
    lookback_seconds: int
    decision_timestamp_us: int
    first_bucket: int
    end_bucket_exclusive: int
    histories: Mapping[str, _SegmentBuckets]
    _sparse_series_cache: dict[str, tuple[tuple[int, int], ...]] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )
    _write_total_cache: dict[str, int] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )

    @property
    def complete_bucket_count(self) -> int:
        return max(0, self.end_bucket_exclusive - self.first_bucket)

    def write_metrics(
        self,
        segment_ids: Iterable[str],
        *,
        robust_top_fraction: float,
    ) -> HostWriteBurstMetrics:
        """Aggregate a Segment set, retaining zero buckets in both means."""

        if (
            not math.isfinite(robust_top_fraction)
            or not 0.0 < robust_top_fraction <= 1.0
        ):
            raise ValueError("robust_top_fraction must be in (0, 1]")
        bucket_count = self.complete_bucket_count
        if bucket_count <= 0:
            return HostWriteBurstMetrics(
                bucket_count=0,
                total_write_blocks=0,
                mean_write_blocks=0.0,
                max_write_blocks=0,
                robust_peak_write_blocks=0.0,
                max_to_mean_ratio=1.0,
                robust_top_fraction=robust_top_fraction,
            )
        aggregate: dict[int, int] = {}
        total = 0
        for segment_id in segment_ids:
            for bucket, blocks in self.sparse_write_series(segment_id):
                aggregate[bucket] = aggregate.get(bucket, 0) + blocks
                total += blocks
        if total <= 0:
            return HostWriteBurstMetrics(
                bucket_count=bucket_count,
                total_write_blocks=0,
                mean_write_blocks=0.0,
                max_write_blocks=0,
                robust_peak_write_blocks=0.0,
                max_to_mean_ratio=1.0,
                robust_top_fraction=robust_top_fraction,
            )
        mean = total / bucket_count
        maximum = max(aggregate.values(), default=0)
        top_count = max(1, math.ceil(bucket_count * robust_top_fraction))
        top_values = sorted(aggregate.values(), reverse=True)[:top_count]
        robust_peak = sum(top_values) / top_count
        return HostWriteBurstMetrics(
            bucket_count=bucket_count,
            total_write_blocks=total,
            mean_write_blocks=mean,
            max_write_blocks=maximum,
            robust_peak_write_blocks=robust_peak,
            max_to_mean_ratio=maximum / mean,
            robust_top_fraction=robust_top_fraction,
        )

    def sparse_write_series(self, segment_id: str) -> tuple[tuple[int, int], ...]:
        """Return this lookback's non-zero buckets using zero-based offsets.

        The returned values are exact host-write pages.  Missing buckets are
        implicit zeros; migration and GC traffic never enter this tracker.
        """

        cached = self._sparse_series_cache.get(segment_id)
        if cached is not None:
            return cached
        history = self.histories.get(segment_id)
        if history is None or self.complete_bucket_count <= 0:
            result: tuple[tuple[int, int], ...] = ()
            self._sparse_series_cache[segment_id] = result
            self._write_total_cache[segment_id] = 0
            return result
        result: list[tuple[int, int]] = []
        for bucket, blocks in history.completed:
            if self.first_bucket <= bucket < self.end_bucket_exclusive and blocks:
                result.append((bucket - self.first_bucket, int(blocks)))
        if (
            history.current_bucket is not None
            and self.first_bucket <= history.current_bucket < self.end_bucket_exclusive
            and history.current_write_blocks
        ):
            result.append((
                history.current_bucket - self.first_bucket,
                int(history.current_write_blocks),
            ))
        frozen = tuple(result)
        self._sparse_series_cache[segment_id] = frozen
        self._write_total_cache[segment_id] = sum(
            blocks for _bucket, blocks in frozen
        )
        return frozen

    def write_total(self, segment_id: str) -> int:
        """Return the exact lookback total, sharing the sparse-series cache."""

        if segment_id not in self._write_total_cache:
            self.sparse_write_series(segment_id)
        return self._write_total_cache[segment_id]

    def historical_burst(self, segment_ids: Iterable[str]) -> float:
        """Return max/mean for an aggregate Segment set, including zero buckets."""

        return self.write_metrics(
            segment_ids,
            robust_top_fraction=1.0 / max(1, self.complete_bucket_count),
        ).max_to_mean_ratio


class HostWriteBurstTracker:
    """Retain sparse non-zero Segment buckets for a bounded lookback."""

    source = "host_trace_replay"

    def __init__(self, *, bucket_seconds: int, lookback_seconds: int) -> None:
        if bucket_seconds <= 0:
            raise ValueError("burst bucket_seconds must be positive")
        if lookback_seconds <= 0:
            raise ValueError("burst lookback_seconds must be positive")
        if lookback_seconds < bucket_seconds:
            raise ValueError("burst lookback must cover at least one bucket")
        self.bucket_seconds = bucket_seconds
        self.lookback_seconds = lookback_seconds
        self._bucket_us = bucket_seconds * 1_000_000
        self._segments: dict[str, _SegmentBuckets] = {}
        self._observed_host_requests = 0
        self._observed_host_write_blocks = 0
        self._latest_timestamp_us: int | None = None

    def observe(
        self,
        *,
        segment_id: str,
        timestamp_us: int,
        length_4k: int,
    ) -> None:
        self._observe_aggregate(
            segment_id=segment_id,
            timestamp_us=timestamp_us,
            request_count=1,
            length_4k=length_4k,
        )

    def observe_bucket(
        self,
        *,
        segment_id: str,
        bucket_start_timestamp_us: int,
        request_count: int,
        write_blocks: int,
    ) -> None:
        """Ingest one exact native aggregate without expanding its requests."""

        if bucket_start_timestamp_us % self._bucket_us != 0:
            raise ValueError("host burst aggregate is not bucket aligned")
        self._observe_aggregate(
            segment_id=segment_id,
            timestamp_us=bucket_start_timestamp_us,
            request_count=request_count,
            length_4k=write_blocks,
        )

    def _observe_aggregate(
        self,
        *,
        segment_id: str,
        timestamp_us: int,
        request_count: int,
        length_4k: int,
    ) -> None:
        if (
            not segment_id
            or timestamp_us < 0
            or request_count <= 0
            or length_4k <= 0
        ):
            raise ValueError("host burst observation is invalid")
        if (
            self._latest_timestamp_us is not None
            and timestamp_us < self._latest_timestamp_us
        ):
            raise ValueError("host burst timestamps regress")
        self._latest_timestamp_us = timestamp_us
        bucket = timestamp_us // self._bucket_us
        history = self._segments.setdefault(segment_id, _SegmentBuckets())
        if history.current_bucket is None:
            history.current_bucket = bucket
        elif bucket < history.current_bucket:
            raise ValueError(f"host burst timestamps regress for Segment {segment_id}")
        elif bucket > history.current_bucket:
            history.completed.append((
                history.current_bucket,
                history.current_write_blocks,
            ))
            history.current_bucket = bucket
            history.current_write_blocks = 0
        history.current_write_blocks += length_4k
        self._observed_host_requests += request_count
        self._observed_host_write_blocks += length_4k

    def snapshot(self, decision_timestamp_us: int) -> HostWriteBurstSnapshot:
        if decision_timestamp_us < 0:
            raise ValueError("decision_timestamp_us must be non-negative")
        # Exclude the currently open partial bucket.  Hour-scale control points
        # aligned to the configured bucket retain the complete preceding bucket.
        end_bucket = decision_timestamp_us // self._bucket_us
        start_us = max(
            0,
            decision_timestamp_us - self.lookback_seconds * 1_000_000,
        )
        first_bucket = (start_us + self._bucket_us - 1) // self._bucket_us
        for history in self._segments.values():
            while history.completed and history.completed[0][0] < first_bucket:
                history.completed.popleft()
        return HostWriteBurstSnapshot(
            bucket_seconds=self.bucket_seconds,
            lookback_seconds=self.lookback_seconds,
            decision_timestamp_us=decision_timestamp_us,
            first_bucket=first_bucket,
            end_bucket_exclusive=end_bucket,
            histories=self._segments,
        )

    def diagnostics(self) -> dict[str, object]:
        retained_nonzero_buckets = sum(
            len(history.completed)
            + int(history.current_bucket is not None)
            for history in self._segments.values()
        )
        return {
            "burst_source": self.source,
            "burst_bucket_seconds": self.bucket_seconds,
            "burst_lookback_seconds": self.lookback_seconds,
            "observed_host_requests": self._observed_host_requests,
            "observed_host_write_blocks": self._observed_host_write_blocks,
            "tracked_segments": len(self._segments),
            "retained_nonzero_segment_buckets": retained_nonzero_buckets,
            "partial_bucket_policy": "exclude_open_bucket",
        }


@dataclass(frozen=True)
class SSDHostWriteWindow:
    """One complete wall-clock-aligned host-write load window."""

    start_timestamp_us: int
    end_timestamp_us: int
    host_write_blocks_by_ssd: Mapping[int, int]

    def summary(self) -> dict[str, float]:
        values = tuple(self.host_write_blocks_by_ssd.values())
        mean = sum(values) / len(values) if values else 0.0
        ordered = sorted(values)

        def percentile(fraction: float) -> float:
            if not ordered:
                return 0.0
            position = (len(ordered) - 1) * fraction
            lower = math.floor(position)
            upper = math.ceil(position)
            if lower == upper:
                return float(ordered[lower])
            weight = position - lower
            return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

        coefficient_of_variation = (
            math.sqrt(
                sum((value - mean) ** 2 for value in values) / len(values)
            )
            / mean
            if mean > 0.0
            else 0.0
        )
        return {
            "mean_host_write_blocks": mean,
            "p95_host_write_blocks": percentile(0.95),
            "p99_host_write_blocks": percentile(0.99),
            "max_to_mean_ratio": max(values) / mean if mean > 0.0 else 0.0,
            "coefficient_of_variation": coefficient_of_variation,
        }


HostWriteWindowCallback = Callable[[SSDHostWriteWindow], None]


class SSDHostWriteWindowTracker:
    """Stream complete aligned per-SSD host-write windows with explicit zeros."""

    def __init__(
        self,
        *,
        ssd_ids: Sequence[int],
        bucket_seconds: int,
        start_timestamp_us: int,
        callback: HostWriteWindowCallback | None,
    ) -> None:
        if not ssd_ids or len(set(ssd_ids)) != len(ssd_ids):
            raise ValueError("temporal-load SSD ids must be non-empty and unique")
        if bucket_seconds <= 0:
            raise ValueError("temporal-load bucket_seconds must be positive")
        if start_timestamp_us < 0:
            raise ValueError("temporal-load start timestamp must be non-negative")
        self.ssd_ids = tuple(sorted(ssd_ids))
        self.bucket_seconds = bucket_seconds
        self._bucket_us = bucket_seconds * 1_000_000
        # Only complete wall-clock buckets are emitted.  A non-aligned leading
        # fragment remains part of replay accounting but not this load series.
        self._current_bucket = (
            start_timestamp_us + self._bucket_us - 1
        ) // self._bucket_us
        self._counts = {ssd_id: 0 for ssd_id in self.ssd_ids}
        self._callback = callback
        self._latest_timestamp_us: int | None = None
        self._emitted_windows = 0
        self._observed_host_write_blocks = 0
        self._omitted_leading_partial_write_blocks = 0

    def _emit_until(self, end_bucket_exclusive: int) -> None:
        while self._current_bucket < end_bucket_exclusive:
            window = SSDHostWriteWindow(
                start_timestamp_us=self._current_bucket * self._bucket_us,
                end_timestamp_us=(self._current_bucket + 1) * self._bucket_us,
                host_write_blocks_by_ssd=dict(self._counts),
            )
            if self._callback is not None:
                self._callback(window)
            self._emitted_windows += 1
            self._current_bucket += 1
            self._counts = {ssd_id: 0 for ssd_id in self.ssd_ids}

    def observe(
        self,
        *,
        ssd_id: int,
        timestamp_us: int,
        length_4k: int,
    ) -> None:
        self._observe_aggregate(
            ssd_id=ssd_id,
            timestamp_us=timestamp_us,
            length_4k=length_4k,
        )

    def observe_bucket(
        self,
        *,
        ssd_id: int,
        bucket_start_timestamp_us: int,
        write_blocks: int,
    ) -> None:
        """Ingest one exact native per-SSD bucket aggregate."""

        if bucket_start_timestamp_us % self._bucket_us != 0:
            raise ValueError("temporal-load aggregate is not bucket aligned")
        self._observe_aggregate(
            ssd_id=ssd_id,
            timestamp_us=bucket_start_timestamp_us,
            length_4k=write_blocks,
        )

    def _observe_aggregate(
        self,
        *,
        ssd_id: int,
        timestamp_us: int,
        length_4k: int,
    ) -> None:
        if ssd_id not in self._counts or timestamp_us < 0 or length_4k <= 0:
            raise ValueError("temporal-load observation is invalid")
        if (
            self._latest_timestamp_us is not None
            and timestamp_us < self._latest_timestamp_us
        ):
            raise ValueError("temporal-load timestamps regress")
        self._latest_timestamp_us = timestamp_us
        self._observed_host_write_blocks += length_4k
        bucket = timestamp_us // self._bucket_us
        if bucket < self._current_bucket:
            self._omitted_leading_partial_write_blocks += length_4k
            return
        self._emit_until(bucket)
        self._counts[ssd_id] += length_4k

    def finish(self, end_timestamp_us: int) -> None:
        if end_timestamp_us < 0:
            raise ValueError("temporal-load end timestamp must be non-negative")
        # floor(end / width) excludes an incomplete trailing bucket and emits a
        # bucket ending exactly at the half-open replay boundary.
        self._emit_until(end_timestamp_us // self._bucket_us)

    def diagnostics(self) -> dict[str, object]:
        return {
            "window_source": "host_trace_replay",
            "window_bucket_seconds": self.bucket_seconds,
            "wall_clock_aligned": True,
            "edge_policy": "complete_buckets_only",
            "zero_write_ssds_included": True,
            "emitted_window_count": self._emitted_windows,
            "observed_host_write_blocks": self._observed_host_write_blocks,
            "omitted_leading_partial_write_blocks": (
                self._omitted_leading_partial_write_blocks
            ),
        }


__all__ = [
    "HostWriteBurstMetrics",
    "HostWriteBurstSnapshot",
    "HostWriteBurstTracker",
    "HostWriteWindowCallback",
    "SSDHostWriteWindow",
    "SSDHostWriteWindowTracker",
]
