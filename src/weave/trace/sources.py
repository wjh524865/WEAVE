"""Trace request model and streaming data sources.

Raw trace CSV fields are expressed in 512-byte sectors. Every source exposed
to feature extraction or simulation is normalized to 4 KiB logical blocks and
split at 1 MiB chunk boundaries.
"""
from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Iterator, Mapping, Sequence


RAW_SECTOR_SIZE_BYTES = 512
LOGICAL_BLOCK_SIZE_BYTES = 4096
SECTORS_PER_LOGICAL_BLOCK = (
    LOGICAL_BLOCK_SIZE_BYTES // RAW_SECTOR_SIZE_BYTES
)
CHUNK_SIZE_BYTES = 1024 * 1024
LOGICAL_CHUNK_SIZE_BLOCKS = CHUNK_SIZE_BYTES // LOGICAL_BLOCK_SIZE_BYTES
TEMP_FORMAT_PREFIX = "# wasp-temp-v2 "


def _validate_extent(lba: int, length: int) -> None:
    if lba < 0:
        raise ValueError(f"lba must be non-negative, got {lba}")
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")


def sectors_to_4k_block_range(lba_sectors: int, length_sectors: int) -> range:
    """Return every 4 KiB page touched by a 512-byte-sector extent."""

    _validate_extent(lba_sectors, length_sectors)
    start = lba_sectors // SECTORS_PER_LOGICAL_BLOCK
    if length_sectors == 0:
        return range(start, start)
    end_sector = lba_sectors + length_sectors
    end = (
        end_sector + SECTORS_PER_LOGICAL_BLOCK - 1
    ) // SECTORS_PER_LOGICAL_BLOCK
    return range(start, end)


class IORequest:
    """One trace request with an explicit address unit."""

    __slots__ = (
        "timestamp",
        "disk_id",
        "lba",
        "length",
        "primitive",
        "block_size_bytes",
        "source_sequence",
        "fragment_index",
    )

    def __init__(
        self,
        timestamp: datetime,
        disk_id: str,
        lba: int,
        length: int,
        primitive: str,
        *,
        block_size_bytes: int,
        source_sequence: int | None = None,
        fragment_index: int = 0,
    ):
        _validate_extent(lba, length)
        if block_size_bytes not in (
            RAW_SECTOR_SIZE_BYTES,
            LOGICAL_BLOCK_SIZE_BYTES,
        ):
            raise ValueError(
                f"unsupported block size: {block_size_bytes} bytes"
            )
        if source_sequence is not None and source_sequence < 0:
            raise ValueError("source_sequence must be non-negative")
        if fragment_index < 0:
            raise ValueError("fragment_index must be non-negative")
        self.timestamp = timestamp
        self.disk_id = disk_id
        self.lba = lba
        self.length = length
        self.primitive = primitive
        self.block_size_bytes = block_size_bytes
        self.source_sequence = source_sequence
        self.fragment_index = fragment_index

    def is_write_request(self) -> bool:
        return self.primitive.lower() == "1/write"

    def block_range(self) -> range:
        return range(self.lba, self.lba + self.length)

    @staticmethod
    def _parse_timestamp(value: str) -> datetime:
        try:
            return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")

    @classmethod
    def from_csv_row(
        cls,
        row: Mapping[str, str],
        *,
        source_sequence: int,
    ) -> "IORequest":
        """Parse one raw CSV row whose LBA and length use 512-byte sectors."""

        return cls(
            timestamp=cls._parse_timestamp(row.get("timestamp", "")),
            disk_id=row.get("disk", ""),
            lba=int(row.get("lba", 0)),
            length=int(row.get("length", 0)),
            primitive=row.get("primitive", ""),
            block_size_bytes=RAW_SECTOR_SIZE_BYTES,
            source_sequence=source_sequence,
        )

    @classmethod
    def from_temp_line(cls, line: str) -> "IORequest":
        """Parse the only supported six-field 4 KiB temp record."""

        fields = line.rstrip("\n").split("\t")
        if len(fields) != 6:
            raise ValueError(
                "4 KiB temp records require six tab-separated fields"
            )
        return cls(
            timestamp=cls._parse_timestamp(fields[0]),
            disk_id=fields[1],
            lba=int(fields[2]),
            length=int(fields[3]),
            primitive="1/write",
            block_size_bytes=LOGICAL_BLOCK_SIZE_BYTES,
            source_sequence=int(fields[4]),
            fragment_index=int(fields[5]),
        )


def iter_request_as_4k_chunks(
    request: IORequest,
    *,
    chunk_size_blocks: int = LOGICAL_CHUNK_SIZE_BLOCKS,
) -> Iterator[IORequest]:
    """Normalize a raw request and split it at 1 MiB chunk boundaries."""

    if request.block_size_bytes != RAW_SECTOR_SIZE_BYTES:
        raise ValueError("normalization accepts only raw 512-byte requests")
    if chunk_size_blocks != LOGICAL_CHUNK_SIZE_BLOCKS:
        raise ValueError(
            "the mapping geometry is fixed at 256 x 4 KiB per 1 MiB chunk"
        )

    touched = sectors_to_4k_block_range(request.lba, request.length)
    cursor = touched.start
    fragment_index = 0
    while cursor < touched.stop:
        chunk_end = (
            (cursor // chunk_size_blocks) + 1
        ) * chunk_size_blocks
        fragment_end = min(touched.stop, chunk_end)
        yield IORequest(
            timestamp=request.timestamp,
            disk_id=request.disk_id,
            lba=cursor,
            length=fragment_end - cursor,
            primitive=request.primitive,
            block_size_bytes=LOGICAL_BLOCK_SIZE_BYTES,
            source_sequence=request.source_sequence,
            fragment_index=fragment_index,
        )
        cursor = fragment_end
        fragment_index += 1


class TraceSource(ABC):
    """Abstract streaming trace source."""

    @abstractmethod
    def __iter__(self) -> Iterator[IORequest]:
        ...

    def label(self) -> str:
        return self.__class__.__name__


class CsvSource(TraceSource):
    """Read one raw CSV lazily in its source 512-byte address unit."""

    def __init__(self, csv_path: Path | str):
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"trace CSV does not exist: {csv_path}")

    def __iter__(self) -> Iterator[IORequest]:
        with self.csv_path.open("r", encoding="utf-8") as handle:
            for source_sequence, row in enumerate(csv.DictReader(handle)):
                if row.get("primitive", "").lower() == "105/unknown":
                    continue
                try:
                    yield IORequest.from_csv_row(
                        row,
                        source_sequence=source_sequence,
                    )
                except (KeyError, TypeError, ValueError):
                    continue

    def label(self) -> str:
        return self.csv_path.name


class Normalized4KiBSource(TraceSource):
    """Convert one raw source to the project's canonical 4 KiB stream."""

    def __init__(self, source: TraceSource):
        self.source = source

    def __iter__(self) -> Iterator[IORequest]:
        for request in self.source:
            yield from iter_request_as_4k_chunks(request)

    def label(self) -> str:
        return f"4KiB({self.source.label()})"


class SegmentSource(CsvSource):
    """Read one striped segment directly from a raw volume trace."""

    def __init__(
        self,
        csv_path: Path | str,
        *,
        total_segments: int,
        segment_index: int,
        chunk_size_blocks: int = LOGICAL_CHUNK_SIZE_BLOCKS,
    ):
        super().__init__(csv_path)
        if total_segments <= 0:
            raise ValueError("total_segments must be positive")
        if not 0 <= segment_index < total_segments:
            raise ValueError(
                f"segment_index must be in [0, {total_segments})"
            )
        if chunk_size_blocks != LOGICAL_CHUNK_SIZE_BLOCKS:
            raise ValueError("segment striping uses fixed 1 MiB chunks")
        self.total_segments = total_segments
        self.segment_index = segment_index
        self.chunk_size_blocks = chunk_size_blocks

    def __iter__(self) -> Iterator[IORequest]:
        for raw_request in super().__iter__():
            for request in iter_request_as_4k_chunks(raw_request):
                chunk_id = request.lba // self.chunk_size_blocks
                if chunk_id % self.total_segments == self.segment_index:
                    yield request

    def label(self) -> str:
        return (
            f"{self.csv_path.stem}#{self.segment_index}/"
            f"{self.total_segments}"
        )


class MergedSource(TraceSource):
    """Wrap a chronological K-way merge as a source."""

    def __init__(self, sources: Sequence[TraceSource]):
        self.sources = list(sources)

    def __iter__(self) -> Iterator[IORequest]:
        from weave.trace.merge import merge_sources

        return merge_sources(self.sources)

    def label(self) -> str:
        return f"Merged({len(self.sources)} sources)"


class TempFileSource(TraceSource):
    """Read a strict, header-bearing 4 KiB preprocessed segment."""

    def __init__(self, temp_path: Path | str):
        self.temp_path = Path(temp_path)
        if not self.temp_path.is_file():
            raise FileNotFoundError(
                f"preprocessed segment does not exist: {temp_path}"
            )

    def label(self) -> str:
        return self.temp_path.name

    @staticmethod
    def _parse_format_header(line: str) -> tuple[int, int]:
        values: dict[str, str] = {}
        for token in line[len(TEMP_FORMAT_PREFIX):].split():
            if "=" in token:
                key, value = token.split("=", 1)
                values[key] = value
        try:
            block_size_bytes = int(values["block_size_bytes"])
            chunk_size_blocks = int(values["chunk_size_blocks"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"invalid temp format header: {line!r}") from exc
        if (
            block_size_bytes != LOGICAL_BLOCK_SIZE_BYTES
            or chunk_size_blocks != LOGICAL_CHUNK_SIZE_BLOCKS
        ):
            raise ValueError(
                "unsupported temp geometry; expected "
                "block_size_bytes=4096 and chunk_size_blocks=256"
            )
        return block_size_bytes, chunk_size_blocks

    def format_contract(self) -> tuple[int, int]:
        with self.temp_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if not line.startswith(TEMP_FORMAT_PREFIX):
                    raise ValueError(
                        "preprocessed temp is missing the required 4 KiB "
                        f"format header: {self.temp_path}"
                    )
                return self._parse_format_header(line)
        raise ValueError(f"preprocessed temp is empty: {self.temp_path}")

    def __iter__(self) -> Iterator[IORequest]:
        saw_header = False
        saw_data = False
        with self.temp_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                if line.startswith(TEMP_FORMAT_PREFIX):
                    if saw_header or saw_data:
                        raise ValueError(
                            "temp format header must appear exactly once "
                            f"before data: {self.temp_path}:{line_number}"
                        )
                    self._parse_format_header(line)
                    saw_header = True
                    continue
                if not saw_header:
                    raise ValueError(
                        "preprocessed temp is missing the required 4 KiB "
                        f"format header: {self.temp_path}"
                    )
                saw_data = True
                try:
                    yield IORequest.from_temp_line(line)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "invalid 4 KiB temp record at "
                        f"{self.temp_path}:{line_number}"
                    ) from exc
        if not saw_header:
            raise ValueError(
                f"preprocessed temp is missing its format header: "
                f"{self.temp_path}"
            )
