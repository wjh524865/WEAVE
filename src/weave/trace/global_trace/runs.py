"""Internal sorted-run I/O shared by source materialization and publication."""
from __future__ import annotations

import heapq
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

from weave.trace.global_trace.format import GLOBAL_TRACE_HEADER, GlobalTraceBuildError, GlobalTraceRecord, record_bytes


ProgressCallback = Callable[[dict[str, object]], None]
WRITE_BUFFER_BYTES = 8 * 1024 * 1024


def merge_iterators(
    iterators: Sequence[Iterator[GlobalTraceRecord]],
) -> Iterator[GlobalTraceRecord]:
    """Merge already-sorted record iterators with deterministic source ties."""

    heap: list[
        tuple[int, int, int, GlobalTraceRecord, Iterator[GlobalTraceRecord]]
    ] = []
    for source_index, iterator in enumerate(iterators):
        try:
            record = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(heap, (
            record.timestamp_us,
            record.compact_volume_id,
            source_index,
            record,
            iterator,
        ))

    while heap:
        _, _, source_index, record, iterator = heapq.heappop(heap)
        yield record
        try:
            next_record = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(heap, (
            next_record.timestamp_us,
            next_record.compact_volume_id,
            source_index,
            next_record,
            iterator,
        ))


def write_run(
    path: Path,
    records: Iterable[GlobalTraceRecord],
    *,
    progress: ProgressCallback | None,
    phase: str,
    progress_every_requests: int,
) -> int:
    """Write one internal sorted run and return its record count."""

    count = 0
    buffer = bytearray()
    with path.open("wb", buffering=1024 * 1024) as handle:
        handle.write(GLOBAL_TRACE_HEADER.encode("ascii"))
        for record in records:
            buffer.extend(record_bytes(record))
            if len(buffer) >= WRITE_BUFFER_BYTES:
                handle.write(buffer)
                buffer.clear()
            count += 1
            if progress is not None and count % progress_every_requests == 0:
                progress({"phase": phase, "write_requests": count})
        if buffer:
            handle.write(buffer)
    if progress is not None:
        progress({"phase": phase, "write_requests": count, "complete": True})
    return count


def iter_run_records(path: Path) -> Iterator[GlobalTraceRecord]:
    """Parse a builder-owned run without repeating public artifact audits."""

    with path.open("rb") as handle:
        if handle.readline() != GLOBAL_TRACE_HEADER.encode("ascii"):
            raise GlobalTraceBuildError(f"invalid internal run header: {path}")
        for line_number, raw_line in enumerate(handle, start=2):
            try:
                fields = raw_line.rstrip(b"\n").split(b"\t")
                if len(fields) != 4:
                    raise ValueError("expected four fields")
                yield GlobalTraceRecord(*map(int, fields))
            except ValueError as exc:
                raise GlobalTraceBuildError(
                    f"invalid internal run record at {path}:{line_number}"
                ) from exc


def merge_run_paths(paths: Sequence[Path]) -> Iterator[GlobalTraceRecord]:
    """Merge builder-owned sorted run files."""

    return merge_iterators([iter_run_records(path) for path in paths])


def _parse_run_line_key(path: Path, line_number: int, raw_line: bytes) -> tuple[int, int]:
    first_tab = raw_line.find(b"\t")
    second_tab = raw_line.find(b"\t", first_tab + 1)
    if first_tab <= 0 or second_tab <= first_tab:
        raise GlobalTraceBuildError(
            f"invalid internal run record at {path}:{line_number}"
        )
    try:
        return (
            int(raw_line[:first_tab]),
            int(raw_line[first_tab + 1:second_tab]),
        )
    except ValueError as exc:
        raise GlobalTraceBuildError(
            f"invalid internal run record at {path}:{line_number}"
        ) from exc


def iter_run_record_lines(path: Path) -> Iterator[tuple[int, int, bytes]]:
    """Yield builder-owned records as final-format bytes plus merge keys."""

    with path.open("rb") as handle:
        if handle.readline() != GLOBAL_TRACE_HEADER.encode("ascii"):
            raise GlobalTraceBuildError(f"invalid internal run header: {path}")
        for line_number, raw_line in enumerate(handle, start=2):
            timestamp_us, compact_volume_id = _parse_run_line_key(
                path,
                line_number,
                raw_line,
            )
            yield timestamp_us, compact_volume_id, raw_line


def merge_run_record_lines(
    paths: Sequence[Path],
) -> Iterator[tuple[int, int, bytes]]:
    """Merge builder-owned run files while preserving final-format rows."""

    heap: list[
        tuple[int, int, int, bytes, Iterator[tuple[int, int, bytes]]]
    ] = []
    for source_index, iterator in enumerate(
        iter_run_record_lines(path) for path in paths
    ):
        try:
            timestamp_us, compact_volume_id, raw_line = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(heap, (
            timestamp_us,
            compact_volume_id,
            source_index,
            raw_line,
            iterator,
        ))

    while heap:
        timestamp_us, compact_volume_id, source_index, raw_line, iterator = (
            heapq.heappop(heap)
        )
        yield timestamp_us, compact_volume_id, raw_line
        try:
            next_timestamp_us, next_compact_volume_id, next_raw_line = next(
                iterator
            )
        except StopIteration:
            continue
        heapq.heappush(heap, (
            next_timestamp_us,
            next_compact_volume_id,
            source_index,
            next_raw_line,
            iterator,
        ))
