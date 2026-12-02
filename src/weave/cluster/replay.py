"""Streaming cursor over frozen global-trace epoch boundaries."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from weave.trace.global_trace import GLOBAL_TRACE_TIME_INDEX_SCHEMA, GlobalTraceBuildError, GlobalTraceRecord, iter_global_trace


def global_trace_time_index_position(
    path: Path | str,
    start_timestamp_us: int,
) -> tuple[int, int] | None:
    """Return nearest ``(record_index, byte_offset)`` at or before start."""

    path = Path(path)
    selected: tuple[int, int] | None = None
    previous_bucket: int | None = None
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            if handle.readline() != f"# {GLOBAL_TRACE_TIME_INDEX_SCHEMA}\n":
                raise GlobalTraceBuildError(f"invalid global trace time index: {path}")
            if handle.readline().rstrip("\n") != (
                "bucket_start_us\tfirst_timestamp_us\trecord_index\tbyte_offset"
            ):
                raise GlobalTraceBuildError(f"invalid global trace time index columns: {path}")
            for line_number, line in enumerate(handle, start=3):
                try:
                    bucket, first_timestamp, record_index, byte_offset = map(
                        int,
                        line.rstrip("\n").split("\t"),
                    )
                except ValueError as exc:
                    raise GlobalTraceBuildError(
                        f"invalid global trace time index at {path}:{line_number}"
                    ) from exc
                if (
                    bucket < 0
                    or first_timestamp < bucket
                    or record_index < 0
                    or byte_offset < 0
                    or (previous_bucket is not None and bucket <= previous_bucket)
                ):
                    raise GlobalTraceBuildError(
                        f"invalid global trace time index at {path}:{line_number}"
                    )
                previous_bucket = bucket
                if bucket > start_timestamp_us:
                    break
                selected = (record_index, byte_offset)
    except OSError as exc:
        raise GlobalTraceBuildError(f"cannot read global trace time index: {path}") from exc
    return selected


def global_trace_time_index_offset(
    path: Path | str,
    start_timestamp_us: int,
) -> int | None:
    """Return the nearest indexed text byte offset at or before ``start``."""

    position = global_trace_time_index_position(path, start_timestamp_us)
    return position[1] if position is not None else None


class GlobalTraceCursor:
    """Keep one-record lookahead while the global trace remains streaming."""

    def __init__(
        self,
        trace_path: Path | str,
        *,
        start_timestamp_us: int,
        time_index_path: Path | str,
    ) -> None:
        if start_timestamp_us < 0:
            raise ValueError("start_timestamp_us must be non-negative")
        self.trace_path = Path(trace_path)
        offset = global_trace_time_index_offset(
            time_index_path,
            start_timestamp_us,
        )
        self._records: Iterator[GlobalTraceRecord] = iter_global_trace(
            self.trace_path,
            byte_offset=offset,
        )
        self._next = next(self._records, None)
        while self._next is not None and self._next.timestamp_us < start_timestamp_us:
            self._next = next(self._records, None)

    @property
    def exhausted(self) -> bool:
        return self._next is None

    @property
    def next_timestamp_us(self) -> int | None:
        return self._next.timestamp_us if self._next is not None else None

    def records_before(self, timestamp_us: int) -> Iterator[GlobalTraceRecord]:
        """Yield records with timestamp strictly below one epoch boundary."""

        while self._next is not None and self._next.timestamp_us < timestamp_us:
            current = self._next
            self._next = next(self._records, None)
            yield current


__all__ = [
    "GlobalTraceCursor",
    "global_trace_time_index_offset",
    "global_trace_time_index_position",
]
