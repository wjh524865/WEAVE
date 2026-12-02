"""Validated range reads for the native fixed-width Segment burst cache."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import sys
from time import monotonic
from typing import Callable, Mapping

import numpy as np


BINARY_BURST_MAGIC = b"WASPGBB1"
BINARY_BURST_HEADER = struct.Struct("<8sQQQ")
BINARY_BURST_RECORD = struct.Struct("<QQQQQ")
_BINARY_BURST_DTYPE = np.dtype([
    ("bucket_start_us", "<u8"),
    ("compact_volume_id", "<u8"),
    ("segment_index", "<u8"),
    ("host_requests", "<u8"),
    ("write_blocks", "<u8"),
])


@dataclass(frozen=True)
class BinaryBurstScan:
    """Exact counters for one half-open cache range."""

    total_cache_rows: int
    first_row: int
    last_row: int
    rows_scanned: int
    host_requests: int
    write_blocks: int
    elapsed_seconds: float


@dataclass(frozen=True)
class BinaryBurstAggregate:
    """Exact per-key counters plus scan diagnostics."""

    host_requests_by_key: Mapping[tuple[int, int], int]
    write_blocks_by_key: Mapping[tuple[int, int], int]
    matched_rows: int
    scan: BinaryBurstScan


class BinaryBurstReader:
    """Validate once, then stream or aggregate a timestamp range."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser().resolve()
        with self.path.open("rb") as handle:
            try:
                magic, record_bytes, record_count, reserved = (
                    BINARY_BURST_HEADER.unpack(
                        handle.read(BINARY_BURST_HEADER.size)
                    )
                )
            except struct.error as exc:
                raise ValueError(
                    f"invalid binary burst cache: {self.path}"
                ) from exc
        if (
            magic != BINARY_BURST_MAGIC
            or record_bytes != BINARY_BURST_RECORD.size
            or record_bytes != _BINARY_BURST_DTYPE.itemsize
            or reserved != 0
            or self.path.stat().st_size
            != BINARY_BURST_HEADER.size + record_count * record_bytes
        ):
            raise ValueError(f"invalid binary burst cache: {self.path}")
        self.record_count = int(record_count)
        self._rows = (
            np.memmap(
                self.path,
                mode="r",
                dtype=_BINARY_BURST_DTYPE,
                offset=BINARY_BURST_HEADER.size,
                shape=(self.record_count,),
            )
            if self.record_count
            else np.empty(0, dtype=_BINARY_BURST_DTYPE)
        )

    def _lower_bound(self, timestamp_us: int) -> int:
        low = 0
        high = self.record_count
        while low < high:
            middle = (low + high) // 2
            if int(self._rows[middle]["bucket_start_us"]) < timestamp_us:
                low = middle + 1
            else:
                high = middle
        return low

    def span(
        self,
        start_timestamp_us: int | None,
        end_timestamp_us: int | None,
    ) -> tuple[int, int]:
        if (
            start_timestamp_us is not None
            and (type(start_timestamp_us) is not int or start_timestamp_us < 0)
        ):
            raise ValueError("binary burst start timestamp must be nonnegative")
        if (
            end_timestamp_us is not None
            and (type(end_timestamp_us) is not int or end_timestamp_us < 0)
        ):
            raise ValueError("binary burst end timestamp must be nonnegative")
        if (
            start_timestamp_us is not None
            and end_timestamp_us is not None
            and end_timestamp_us <= start_timestamp_us
        ):
            raise ValueError("binary burst range must be non-empty")
        first = (
            self._lower_bound(start_timestamp_us)
            if start_timestamp_us is not None
            else 0
        )
        last = (
            self._lower_bound(end_timestamp_us)
            if end_timestamp_us is not None
            else self.record_count
        )
        return first, last

    @staticmethod
    def _valid_order(rows: np.ndarray) -> bool:
        if len(rows) <= 1:
            return True
        bucket = rows["bucket_start_us"]
        compact = rows["compact_volume_id"]
        segment = rows["segment_index"]
        ordered = (
            (bucket[1:] > bucket[:-1])
            | (
                (bucket[1:] == bucket[:-1])
                & (
                    (compact[1:] > compact[:-1])
                    | (
                        (compact[1:] == compact[:-1])
                        & (segment[1:] > segment[:-1])
                    )
                )
            )
        )
        return bool(np.all(ordered))

    def _chunks(
        self,
        first: int,
        last: int,
        *,
        chunk_rows: int,
    ):
        if chunk_rows <= 0:
            raise ValueError("binary burst chunk size must be positive")
        previous: tuple[int, int, int] | None = None
        for offset in range(first, last, chunk_rows):
            rows = self._rows[offset:min(last, offset + chunk_rows)]
            if len(rows) == 0:
                continue
            first_key = (
                int(rows[0]["bucket_start_us"]),
                int(rows[0]["compact_volume_id"]),
                int(rows[0]["segment_index"]),
            )
            if (
                (previous is not None and first_key <= previous)
                or not self._valid_order(rows)
                or bool(np.any(rows["host_requests"] == 0))
                or bool(np.any(rows["write_blocks"] == 0))
            ):
                raise ValueError("binary burst cache rows are invalid")
            previous = (
                int(rows[-1]["bucket_start_us"]),
                int(rows[-1]["compact_volume_id"]),
                int(rows[-1]["segment_index"]),
            )
            yield rows

    def scan(
        self,
        observer: Callable[[int, int, int, int, int], None],
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        slice_output: Path | None = None,
        chunk_rows: int = 200_000,
    ) -> BinaryBurstScan:
        """Stream a validated range to a caller-owned record observer."""

        first, last = self.span(start_timestamp_us, end_timestamp_us)
        started = monotonic()
        requests = 0
        blocks = 0
        output = None
        try:
            if slice_output is not None:
                slice_output.parent.mkdir(parents=True, exist_ok=True)
                output = slice_output.open("wb")
                output.write(BINARY_BURST_HEADER.pack(
                    BINARY_BURST_MAGIC,
                    BINARY_BURST_RECORD.size,
                    last - first,
                    0,
                ))
            for rows in self._chunks(first, last, chunk_rows=chunk_rows):
                if output is not None:
                    output.write(rows.tobytes())
                requests += int(rows["host_requests"].sum(dtype=np.uint64))
                blocks += int(rows["write_blocks"].sum(dtype=np.uint64))
                for row in rows:
                    observer(
                        int(row["bucket_start_us"]),
                        int(row["compact_volume_id"]),
                        int(row["segment_index"]),
                        int(row["host_requests"]),
                        int(row["write_blocks"]),
                    )
        finally:
            if output is not None:
                output.close()
        return BinaryBurstScan(
            total_cache_rows=self.record_count,
            first_row=first,
            last_row=last,
            rows_scanned=last - first,
            host_requests=requests,
            write_blocks=blocks,
            elapsed_seconds=monotonic() - started,
        )

    def aggregate(
        self,
        keys: Mapping[tuple[int, int], str],
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        progress_every_rows: int = 10_000_000,
        chunk_rows: int = 1_000_000,
    ) -> BinaryBurstAggregate:
        """Vectorize exact request/write totals for a sparse Segment key set."""

        if not keys:
            raise ValueError("binary burst aggregation requires at least one key")
        if len(set(keys.values())) != len(keys):
            raise ValueError("binary burst aggregation has duplicate identities")
        if progress_every_rows < 0:
            raise ValueError("binary burst progress interval must be nonnegative")
        ordered_keys = sorted(keys)
        if any(
            compact < 0
            or compact > 0xffffffff
            or segment < 0
            or segment > 0xffffffff
            for compact, segment in ordered_keys
        ):
            raise ValueError("binary burst aggregation key exceeds 32 bits")
        encoded = np.asarray(
            [
                (compact << 32) | segment
                for compact, segment in ordered_keys
            ],
            dtype=np.uint64,
        )
        requests_by_key = np.zeros(len(ordered_keys), dtype=np.uint64)
        blocks_by_key = np.zeros(len(ordered_keys), dtype=np.uint64)
        first, last = self.span(start_timestamp_us, end_timestamp_us)
        started = monotonic()
        scanned = 0
        next_progress = progress_every_rows
        matched_rows = 0
        total_requests = 0
        total_blocks = 0
        for rows in self._chunks(first, last, chunk_rows=chunk_rows):
            total_requests += int(
                rows["host_requests"].sum(dtype=np.uint64)
            )
            total_blocks += int(rows["write_blocks"].sum(dtype=np.uint64))
            row_keys = (
                (rows["compact_volume_id"] << np.uint64(32))
                | rows["segment_index"]
            )
            positions = np.searchsorted(encoded, row_keys)
            bounded = np.minimum(positions, len(encoded) - 1)
            matched = (positions < len(encoded)) & (encoded[bounded] == row_keys)
            if bool(np.any(matched)):
                selected_positions = positions[matched]
                np.add.at(
                    requests_by_key,
                    selected_positions,
                    rows["host_requests"][matched],
                )
                np.add.at(
                    blocks_by_key,
                    selected_positions,
                    rows["write_blocks"][matched],
                )
                matched_rows += int(np.count_nonzero(matched))
            scanned += len(rows)
            if progress_every_rows and scanned >= next_progress:
                elapsed = monotonic() - started
                rate = scanned / elapsed if elapsed > 0 else 0.0
                print(
                    "[binary-burst-census] "
                    f"rows={scanned}/{last - first} "
                    f"elapsed={elapsed:.1f}s rate={rate:.0f} rows/s",
                    file=sys.stderr,
                    flush=True,
                )
                while next_progress <= scanned:
                    next_progress += progress_every_rows
        elapsed = monotonic() - started
        return BinaryBurstAggregate(
            host_requests_by_key={
                key: int(requests_by_key[index])
                for index, key in enumerate(ordered_keys)
            },
            write_blocks_by_key={
                key: int(blocks_by_key[index])
                for index, key in enumerate(ordered_keys)
            },
            matched_rows=matched_rows,
            scan=BinaryBurstScan(
                total_cache_rows=self.record_count,
                first_row=first,
                last_row=last,
                rows_scanned=last - first,
                host_requests=total_requests,
                write_blocks=total_blocks,
                elapsed_seconds=elapsed,
            ),
        )


__all__ = [
    "BINARY_BURST_HEADER",
    "BINARY_BURST_MAGIC",
    "BINARY_BURST_RECORD",
    "BinaryBurstAggregate",
    "BinaryBurstReader",
    "BinaryBurstScan",
]
