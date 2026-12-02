"""Fixed-horizon online lifecycle profile source."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Deque

from weave.features.profile import SegmentProfile
from weave.trace.global_trace import format_timestamp_us
from weave.profiler.source import ProfileSnapshot, SegmentProfileEvidence, SegmentProfileSource


@dataclass(frozen=True)
class _IntervalSample:
    previous_timestamp_us: int
    timestamp_us: int
    own_write_distance: int
    real_wall_clock_seconds: float


@dataclass
class _SegmentHistory:
    first_timestamp_us: int | None = None
    last_timestamp_us: int | None = None
    own_write_position: int = 0
    last_by_page: dict[int, tuple[int, int]] = field(default_factory=dict)
    intervals: Deque[_IntervalSample] = field(default_factory=deque)
    write_events: Deque[tuple[int, int]] = field(default_factory=deque)
    request_events: Deque[int] = field(default_factory=deque)


def _equal_frequency_means(values: list[float], buckets: int) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)
    count = len(ordered)
    means = []
    for index in range(buckets):
        start = index * count // buckets
        end = (index + 1) * count // buckets
        if end > start:
            means.append(sum(ordered[start:end]) / (end - start))
        else:
            means.append(float(ordered[min(start, count - 1)]))
    return means


class OnlineSegmentProfiler(SegmentProfileSource):
    """Track overwrite intervals without reading future requests.

    Completed intervals are included only when both endpoints fall in the
    fixed history horizon. Last writes without a later overwrite remain
    right-censored ``pending`` evidence and are not treated as completed BITs.
    """

    def __init__(
        self,
        *,
        horizon_seconds: int,
        min_completed_intervals: int = 10,
        bit_decile_buckets: int = 10,
    ) -> None:
        if horizon_seconds <= 0:
            raise ValueError("horizon_seconds must be positive")
        if min_completed_intervals <= 0:
            raise ValueError("min_completed_intervals must be positive")
        if bit_decile_buckets <= 0:
            raise ValueError("bit_decile_buckets must be positive")
        self.name = "online"
        self.horizon_seconds = horizon_seconds
        self.min_completed_intervals = min_completed_intervals
        self.bit_decile_buckets = bit_decile_buckets
        self._segments: dict[str, _SegmentHistory] = {}
        self._observed_host_requests = 0
        self._processed_touched_4k_pages = 0
        self._snapshot_seconds = 0.0

    def observe(
        self,
        *,
        segment_id: str,
        timestamp_us: int,
        lba_4k: int,
        length_4k: int,
    ) -> None:
        if not segment_id:
            raise ValueError("segment_id is required")
        if timestamp_us < 0 or lba_4k < 0 or length_4k <= 0:
            raise ValueError("online profile observation is invalid")
        self._observed_host_requests += 1
        self._processed_touched_4k_pages += length_4k
        history = self._segments.setdefault(segment_id, _SegmentHistory())
        if (
            history.last_timestamp_us is not None
            and timestamp_us < history.last_timestamp_us
        ):
            raise ValueError(f"timestamps regress for Segment {segment_id}")
        if history.first_timestamp_us is None:
            history.first_timestamp_us = timestamp_us
        history.last_timestamp_us = timestamp_us
        history.write_events.append((timestamp_us, length_4k))
        history.request_events.append(timestamp_us)

        for page in range(lba_4k, lba_4k + length_4k):
            previous = history.last_by_page.get(page)
            if previous is not None:
                previous_timestamp_us, previous_position = previous
                history.intervals.append(_IntervalSample(
                    previous_timestamp_us=previous_timestamp_us,
                    timestamp_us=timestamp_us,
                    own_write_distance=(
                        history.own_write_position - previous_position
                    ),
                    real_wall_clock_seconds=(
                        timestamp_us - previous_timestamp_us
                    ) / 1_000_000.0,
                ))
            history.last_by_page[page] = (
                timestamp_us,
                history.own_write_position,
            )
            history.own_write_position += 1

    def snapshot(self, decision_timestamp_us: int) -> ProfileSnapshot:
        if decision_timestamp_us < 0:
            raise ValueError("decision_timestamp_us must be non-negative")
        started = time.perf_counter()
        start_us = decision_timestamp_us - self.horizon_seconds * 1_000_000
        profiles: dict[str, SegmentProfile] = {}
        evidence: dict[str, SegmentProfileEvidence] = {}

        for segment_id, history in sorted(self._segments.items()):
            while (
                history.intervals
                and history.intervals[0].timestamp_us < start_us
            ):
                history.intervals.popleft()
            while history.write_events and history.write_events[0][0] < start_us:
                history.write_events.popleft()
            while history.request_events and history.request_events[0] < start_us:
                history.request_events.popleft()

            completed = [
                sample
                for sample in history.intervals
                if sample.previous_timestamp_us >= start_us
                and sample.timestamp_us < decision_timestamp_us
            ]
            pending = sum(
                1
                for timestamp_us, _ in history.last_by_page.values()
                if start_us <= timestamp_us < decision_timestamp_us
            )
            denominator = len(completed) + pending
            confidence = len(completed) / denominator if denominator else 0.0
            first = history.first_timestamp_us
            observed_seconds = (
                max(0, decision_timestamp_us - first) / 1_000_000.0
                if first is not None else 0.0
            )
            window_writes = sum(
                blocks
                for timestamp_us, blocks in history.write_events
                if timestamp_us < decision_timestamp_us
            )
            window_requests = sum(
                1
                for timestamp_us in history.request_events
                if timestamp_us < decision_timestamp_us
            )
            eligible = (
                len(completed) >= self.min_completed_intervals
                and window_writes > 0
            )
            reason = "eligible" if eligible else (
                "insufficient_completed_intervals"
                if len(completed) < self.min_completed_intervals
                else "no_writes_in_horizon"
            )
            evidence[segment_id] = SegmentProfileEvidence(
                segment_id=segment_id,
                window_start_timestamp_us=start_us,
                window_end_timestamp_us=decision_timestamp_us,
                horizon_seconds=self.horizon_seconds,
                window_write_blocks=window_writes,
                completed_intervals=len(completed),
                pending_intervals=pending,
                confidence=confidence,
                observed_seconds=observed_seconds,
                eligible=eligible,
                reason=reason,
            )
            if not eligible:
                continue

            own_distances = [
                float(sample.own_write_distance) for sample in completed
            ]
            real_intervals = [
                sample.real_wall_clock_seconds for sample in completed
            ]
            active_seconds = min(
                float(self.horizon_seconds),
                max(observed_seconds, 1e-6),
            )
            profile = SegmentProfile(
                segment_id=segment_id,
                total_writes=window_requests,
                write_blocks=window_writes,
                time_span_seconds=active_seconds,
                write_rate=window_writes / active_seconds,
                # Burst is accounted independently from host replay.  These
                # compatibility fields describe only the whole profile window.
                burst_factor=1.0,
                avg_request_size_blocks=(
                    window_writes / window_requests if window_requests else 0.0
                ),
                unique_vbas_est=len(history.last_by_page),
                window_size_seconds=self.horizon_seconds,
                write_counts_per_window=[window_writes],
                window_base_ts=start_us / 1_000_000.0,
                analysis_time_start=format_timestamp_us(max(0, start_us)) or "",
                analysis_time_end=(
                    format_timestamp_us(decision_timestamp_us) or ""
                ),
                bit_invalidation_times=[int(value) for value in own_distances],
                bit_decile_buckets=self.bit_decile_buckets,
                bit_decile_means=_equal_frequency_means(
                    own_distances,
                    self.bit_decile_buckets,
                ),
                real_wall_clock_bit_decile_means=_equal_frequency_means(
                    real_intervals,
                    self.bit_decile_buckets,
                ),
                active_first_ts=(
                    first if first is not None else decision_timestamp_us
                ) / 1_000_000.0,
                active_last_ts=(
                    history.last_timestamp_us
                    if history.last_timestamp_us is not None
                    else decision_timestamp_us
                ) / 1_000_000.0,
            )
            profiles[segment_id] = profile

        result = ProfileSnapshot(
            decision_timestamp_us=decision_timestamp_us,
            horizon_seconds=self.horizon_seconds,
            profiles=profiles,
            evidence=evidence,
        )
        self._snapshot_seconds += time.perf_counter() - started
        return result

    def diagnostics(self) -> dict[str, object]:
        return {
            "profile_source": self.name,
            "profile_horizon_seconds": self.horizon_seconds,
            "min_completed_intervals": self.min_completed_intervals,
            "observed_host_requests": self._observed_host_requests,
            "processed_touched_4k_pages": self._processed_touched_4k_pages,
            "snapshot_processing_seconds": self._snapshot_seconds,
            "observe_processing_seconds": "included_in_host_replay_wall_time",
        }


__all__ = [
    "OnlineSegmentProfiler",
]
