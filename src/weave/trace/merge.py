"""Chronological K-way merge for normalized trace streams."""
from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Iterator, Sequence

from weave.trace.sources import IORequest, LOGICAL_BLOCK_SIZE_BYTES, TraceSource


class SideChannel(ABC):
    """Optional observer fed from the exact merged measurement stream."""

    @abstractmethod
    def feed(self, request: IORequest, block_index: int) -> None:
        ...


def _merge_key(
    request: IORequest,
    source_index: int,
) -> tuple[datetime, int, int, int, str, int]:
    if request.source_sequence is None:
        raise ValueError(
            "merged 4 KiB requests must retain source_sequence"
        )
    return (
        request.timestamp,
        request.source_sequence,
        request.fragment_index,
        source_index,
        request.disk_id,
        request.lba,
    )


def merge_sources(
    sources: Sequence[TraceSource],
    *,
    side_channel: SideChannel | None = None,
) -> Iterator[IORequest]:
    """Merge K sorted 4 KiB sources in ``O(N log K)`` time."""

    heap: list[
        tuple[
            tuple[datetime, int, int, int, str, int],
            IORequest,
            Iterator[IORequest],
            int,
        ]
    ] = []
    for source_index, source in enumerate(sources):
        iterator = iter(source)
        try:
            request = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(
            heap,
            (_merge_key(request, source_index), request, iterator, source_index),
        )

    block_index = 0
    while heap:
        _, request, iterator, source_index = heapq.heappop(heap)
        if request.block_size_bytes != LOGICAL_BLOCK_SIZE_BYTES:
            raise ValueError(
                "merge_sources accepts only normalized 4 KiB requests"
            )
        if side_channel is not None:
            side_channel.feed(request, block_index)
        yield request
        block_index += request.length
        try:
            next_request = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(
            heap,
            (
                _merge_key(next_request, source_index),
                next_request,
                iterator,
                source_index,
            ),
        )
