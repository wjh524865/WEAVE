"""Strict discovery and scanning of raw per-Volume CSVs."""
from __future__ import annotations

import csv
import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Mapping, Sequence

from weave.trace.sources import CHUNK_SIZE_BYTES, RAW_SECTOR_SIZE_BYTES


CHUNK_SIZE_SECTORS = CHUNK_SIZE_BYTES // RAW_SECTOR_SIZE_BYTES
REQUIRED_TRACE_FIELDS = frozenset({
    "timestamp",
    "disk",
    "lba",
    "length",
    "primitive",
})
TRACE_EPOCH = datetime(1970, 1, 1)


class VolumeCsvError(ValueError):
    """A catalog or raw per-Volume CSV violates the trace contract."""


@dataclass(frozen=True)
class CatalogVolume:
    compact_volume_id: int
    volume_id: str
    disk_size_gb: int | None
    trace_path: Path


@dataclass(frozen=True)
class CatalogSelection:
    catalog_volume_count: int
    volumes: tuple[CatalogVolume, ...]
    missing_volume_ids: tuple[str, ...]


@dataclass
class VolumeStats:
    write_requests: int = 0
    first_write_timestamp_us: int | None = None
    last_write_timestamp_us: int | None = None
    total_write_bytes: int = 0
    adjacent_timestamp_regression_count: int = 0
    source_write_requests: int = 0
    source_write_bytes: int = 0
    before_start_write_requests: int = 0
    before_start_write_bytes: int = 0
    at_or_after_end_write_requests: int = 0
    at_or_after_end_write_bytes: int = 0


@dataclass(frozen=True)
class TraceFileSnapshot:
    """Coordinator-captured stat identity for one exact catalog path."""

    path: Path
    size_bytes: int
    mtime_ns: int
    ctime_ns: int
    device: int
    inode: int


@dataclass(frozen=True)
class TraceFileIdentity:
    """One raw trace file identity frozen during its single-pass scan."""

    path: Path
    size_bytes: int
    mtime_ns: int
    ctime_ns: int
    device: int
    inode: int
    sha256: str


@dataclass(frozen=True)
class VolumeWriteSummary:
    """Aggregate for rows whose normalized primitive equals ``1/write``."""

    compact_volume_id: int
    volume_id: str
    disk_size_gb: int | None
    write_request_count: int
    first_write_timestamp_us: int | None
    last_write_timestamp_us: int | None
    total_write_bytes: int
    adjacent_timestamp_regression_count: int
    source_write_request_count: int
    source_write_bytes: int
    before_start_write_request_count: int
    before_start_write_bytes: int
    at_or_after_end_write_request_count: int
    at_or_after_end_write_bytes: int
    source_identity: TraceFileIdentity


class ParsedVolumeWrite:
    """Mutable hot-path record reused for every row of one CSV."""

    __slots__ = ("timestamp_us", "lba_sectors", "length_sectors")

    def __init__(self) -> None:
        self.timestamp_us = 0
        self.lba_sectors = 0
        self.length_sectors = 0


TimestampRegressionCallback = Callable[[int, int, int, int], None]


def parse_timestamp_us(value: str, *, label: str) -> int:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except (TypeError, ValueError) as exc:
        raise VolumeCsvError(
            f"invalid timestamp at {label}: {value!r}"
        ) from exc
    if parsed.tzinfo is not None:
        raise VolumeCsvError(
            f"timezone-aware timestamp is unsupported at {label}"
        )
    delta = parsed - TRACE_EPOCH
    timestamp_us = (
        delta.days * 86_400_000_000
        + delta.seconds * 1_000_000
        + delta.microseconds
    )
    if timestamp_us < 0:
        raise VolumeCsvError(
            f"timestamp precedes trace epoch at {label}: {value!r}"
        )
    return timestamp_us


def format_timestamp_us(timestamp_us: int | None) -> str | None:
    if timestamp_us is None:
        return None
    return (TRACE_EPOCH + timedelta(microseconds=timestamp_us)).isoformat(
        sep=" ",
        timespec="microseconds",
    )


def _validate_timestamp_window(
    start_timestamp_us: int | None,
    end_timestamp_us: int | None,
) -> None:
    for name, value in (
        ("start_timestamp_us", start_timestamp_us),
        ("end_timestamp_us", end_timestamp_us),
    ):
        if value is not None and (type(value) is not int or value < 0):
            raise VolumeCsvError(
                f"{name} must be a non-negative integer or None"
            )
    if (
        start_timestamp_us is not None
        and end_timestamp_us is not None
        and start_timestamp_us >= end_timestamp_us
    ):
        raise VolumeCsvError(
            "timestamp window must satisfy start_timestamp_us < "
            "end_timestamp_us"
        )


def _file_identity(stat_result: os.stat_result) -> tuple[int, ...]:
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    )


def _trace_identity(
    path: Path,
    stat_result: os.stat_result,
    sha256: str,
) -> TraceFileIdentity:
    return TraceFileIdentity(
        path=path.resolve(),
        size_bytes=stat_result.st_size,
        mtime_ns=stat_result.st_mtime_ns,
        ctime_ns=stat_result.st_ctime_ns,
        device=stat_result.st_dev,
        inode=stat_result.st_ino,
        sha256=sha256,
    )


def snapshot_trace_file(path: Path | str) -> TraceFileSnapshot:
    """Capture a raw CSV identity before any worker is scheduled."""

    resolved = Path(path).resolve()
    try:
        stat_result = resolved.stat()
    except OSError as exc:
        raise VolumeCsvError(f"cannot stat trace {resolved}") from exc
    return TraceFileSnapshot(
        path=resolved,
        size_bytes=stat_result.st_size,
        mtime_ns=stat_result.st_mtime_ns,
        ctime_ns=stat_result.st_ctime_ns,
        device=stat_result.st_dev,
        inode=stat_result.st_ino,
    )


def _snapshot_tuple(snapshot: TraceFileSnapshot) -> tuple[int, ...]:
    return (
        snapshot.device,
        snapshot.inode,
        snapshot.size_bytes,
        snapshot.mtime_ns,
        snapshot.ctime_ns,
    )


def load_catalog_entries(
    catalog_path: Path,
    trace_dir: Path,
) -> list[CatalogVolume]:
    rows = load_volume_metadata(catalog_path)
    return [
        CatalogVolume(
            compact_volume_id=compact_id,
            volume_id=volume_id,
            disk_size_gb=rows[volume_id],
            trace_path=trace_dir / f"{volume_id}.csv",
        )
        for compact_id, volume_id in enumerate(sorted(rows))
    ]


def load_volume_metadata(catalog_path: Path | str) -> dict[str, int]:
    catalog = Path(catalog_path)
    try:
        handle = catalog.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise VolumeCsvError(
            f"cannot open volume metadata catalog {catalog}"
        ) from exc
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is not None:
            duplicate_catalog_fields = sorted({
                field
                for field in ("volume_id", "DiskSize(GB)")
                if reader.fieldnames.count(field) != 1
            })
            if duplicate_catalog_fields:
                raise VolumeCsvError(
                    "metadata catalog must contain each required field exactly once: "
                    f"{duplicate_catalog_fields}"
                )
        if reader.fieldnames is None or "volume_id" not in reader.fieldnames:
            raise VolumeCsvError(
                f"metadata catalog lacks volume_id column: {catalog}"
            )
        if "DiskSize(GB)" not in reader.fieldnames:
            raise VolumeCsvError(
                f"metadata catalog lacks DiskSize(GB) column: {catalog}"
            )
        rows: dict[str, int] = {}
        for row_number, row in enumerate(reader, start=2):
            volume_id = (row.get("volume_id") or "").strip()
            if not volume_id:
                raise VolumeCsvError(
                    f"catalog has empty volume_id at row {row_number}"
                )
            if Path(volume_id).name != volume_id:
                raise VolumeCsvError(
                    f"catalog volume_id is not a safe filename: {volume_id!r}"
                )
            if volume_id in rows:
                raise VolumeCsvError(
                    f"catalog repeats volume_id {volume_id!r}"
                )
            try:
                disk_size_gb = int((row.get("DiskSize(GB)") or "").strip())
            except ValueError as exc:
                raise VolumeCsvError(
                    f"catalog has invalid DiskSize(GB) for {volume_id!r}"
                ) from exc
            if disk_size_gb <= 0:
                raise VolumeCsvError(
                    f"catalog has non-positive DiskSize(GB) for {volume_id!r}"
                )
            rows[volume_id] = disk_size_gb

    if not rows:
        raise VolumeCsvError(f"metadata catalog contains no volumes: {catalog}")
    return rows


def required_trace_columns(
    header: Sequence[str],
    trace_path: Path,
) -> dict[str, int]:
    """Validate the shared raw CSV header and return required column indexes."""

    fields = frozenset(header)
    missing_fields = sorted(REQUIRED_TRACE_FIELDS - fields)
    if missing_fields:
        raise VolumeCsvError(
            f"trace {trace_path} lacks fields: {missing_fields}"
        )
    duplicate_fields = sorted(
        name for name in REQUIRED_TRACE_FIELDS if header.count(name) != 1
    )
    if duplicate_fields:
        raise VolumeCsvError(
            f"trace {trace_path} must contain each required field "
            f"exactly once: {duplicate_fields}"
        )
    return {name: header.index(name) for name in REQUIRED_TRACE_FIELDS}


def select_catalog_volumes(
    entries: Sequence[CatalogVolume],
    *,
    require_all: bool,
) -> CatalogSelection:
    missing = tuple(
        volume.volume_id
        for volume in entries
        if not volume.trace_path.is_file()
    )
    missing_ids = set(missing)
    if missing and require_all:
        preview = ", ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        trace_dir = entries[0].trace_path.parent if entries else Path(".")
        raise VolumeCsvError(
            f"{len(missing)} catalog volumes lack trace CSVs in {trace_dir}: "
            f"{preview}{suffix}"
        )
    return CatalogSelection(
        catalog_volume_count=len(entries),
        volumes=tuple(
            volume
            for volume in entries
            if volume.volume_id not in missing_ids
        ),
        missing_volume_ids=missing,
    )


def load_catalog_selection(
    catalog_path: Path,
    trace_dir: Path,
    *,
    require_all: bool,
) -> CatalogSelection:
    return select_catalog_volumes(
        load_catalog_entries(catalog_path, trace_dir),
        require_all=require_all,
    )


def discover_trace_volumes(
    trace_dir: Path | str,
    *,
    metadata_by_volume: Mapping[str, int] | None = None,
    excluded_csv_names: Sequence[str] = ("volume_describe.csv",),
) -> CatalogSelection:
    """Discover a flat raw-CSV cohort from the files present in ``trace_dir``."""

    root = Path(trace_dir).resolve()
    if not root.is_dir():
        raise VolumeCsvError(f"trace directory does not exist: {root}")
    metadata = metadata_by_volume or {}
    excluded = set(excluded_csv_names)
    discovered: dict[str, Path] = {}
    for path in sorted(root.glob("*.csv")):
        if path.name in excluded:
            continue
        volume_id = path.name[:-4]
        if not volume_id:
            raise VolumeCsvError(f"trace CSV has empty volume_id: {path}")
        if Path(volume_id).name != volume_id:
            raise VolumeCsvError(
                f"trace CSV volume_id is not a safe filename: {volume_id!r}"
            )
        if volume_id in discovered:
            raise VolumeCsvError(f"trace directory repeats volume_id {volume_id!r}")
        discovered[volume_id] = path
    if not discovered:
        raise VolumeCsvError(f"trace directory contains no Volume CSVs: {root}")
    return CatalogSelection(
        catalog_volume_count=len(discovered),
        volumes=tuple(
            CatalogVolume(
                compact_volume_id=compact_id,
                volume_id=volume_id,
                disk_size_gb=metadata.get(volume_id),
                trace_path=discovered[volume_id],
            )
            for compact_id, volume_id in enumerate(sorted(discovered))
        ),
        missing_volume_ids=(),
    )


def iter_parsed_volume_writes(
    volume: CatalogVolume,
    stats: VolumeStats,
    lines: Iterable[str],
    *,
    require_single_chunk: bool,
    on_timestamp_regression: TimestampRegressionCallback | None = None,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
) -> Iterator[ParsedVolumeWrite]:
    """Yield validated writes in an optional half-open timestamp window."""

    _validate_timestamp_window(start_timestamp_us, end_timestamp_us)
    windowed = start_timestamp_us is not None or end_timestamp_us is not None
    previous_timestamp_us: int | None = None
    previous_row_number: int | None = None
    reader = csv.reader(lines)
    try:
        header = next(reader)
    except StopIteration as exc:
        raise VolumeCsvError(f"trace has no header: {volume.trace_path}") from exc
    column = required_trace_columns(header, volume.trace_path)
    required_width = max(column.values()) + 1
    parsed = ParsedVolumeWrite()

    for row_number, row in enumerate(reader, start=2):
        if not row:
            continue
        if len(row) < required_width:
            raise VolumeCsvError(
                f"trace row has too few fields at {volume.trace_path}:{row_number}"
            )
        if row[column["primitive"]].strip().lower() != "1/write":
            continue
        label = f"{volume.trace_path}:{row_number}"
        disk_id = row[column["disk"]].strip()
        if disk_id != volume.volume_id:
            raise VolumeCsvError(
                f"disk field {disk_id!r} does not match catalog volume "
                f"{volume.volume_id!r} at {label}"
            )
        timestamp_us = parse_timestamp_us(row[column["timestamp"]], label=label)
        try:
            lba_sectors = int(row[column["lba"]])
            length_sectors = int(row[column["length"]])
        except ValueError as exc:
            raise VolumeCsvError(f"invalid lba/length at {label}") from exc
        if lba_sectors < 0 or length_sectors <= 0:
            raise VolumeCsvError(
                f"lba must be non-negative and length positive at {label}"
            )
        if require_single_chunk:
            final_sector = lba_sectors + length_sectors - 1
            crosses_chunk = (
                lba_sectors // CHUNK_SIZE_SECTORS
                != final_sector // CHUNK_SIZE_SECTORS
            )
        else:
            crosses_chunk = False
        if crosses_chunk:
            raise VolumeCsvError(
                f"write crosses a 1 MiB chunk boundary at {label}: "
                f"lba={lba_sectors}, length={length_sectors}"
            )
        write_bytes = length_sectors * RAW_SECTOR_SIZE_BYTES
        if windowed:
            stats.source_write_requests += 1
            stats.source_write_bytes += write_bytes
            if (
                start_timestamp_us is not None
                and timestamp_us < start_timestamp_us
            ):
                stats.before_start_write_requests += 1
                stats.before_start_write_bytes += write_bytes
                continue
            if end_timestamp_us is not None and timestamp_us >= end_timestamp_us:
                stats.at_or_after_end_write_requests += 1
                stats.at_or_after_end_write_bytes += write_bytes
                continue
        if (
            previous_timestamp_us is not None
            and timestamp_us < previous_timestamp_us
        ):
            stats.adjacent_timestamp_regression_count += 1
            if on_timestamp_regression is not None:
                assert previous_row_number is not None
                on_timestamp_regression(
                    previous_row_number,
                    previous_timestamp_us,
                    row_number,
                    timestamp_us,
                )
        previous_timestamp_us = timestamp_us
        previous_row_number = row_number
        stats.write_requests += 1
        stats.total_write_bytes += write_bytes
        if (
            stats.first_write_timestamp_us is None
            or timestamp_us < stats.first_write_timestamp_us
        ):
            stats.first_write_timestamp_us = timestamp_us
        if (
            stats.last_write_timestamp_us is None
            or timestamp_us > stats.last_write_timestamp_us
        ):
            stats.last_write_timestamp_us = timestamp_us
        parsed.timestamp_us = timestamp_us
        parsed.lba_sectors = lba_sectors
        parsed.length_sectors = length_sectors
        yield parsed

    if not windowed:
        stats.source_write_requests = stats.write_requests
        stats.source_write_bytes = stats.total_write_bytes


def _hashed_text_lines(handle: BinaryIO, digest: Any) -> Iterator[str]:
    first = True
    for raw_line in handle:
        digest.update(raw_line)
        encoding = "utf-8-sig" if first else "utf-8"
        first = False
        yield raw_line.decode(encoding)


def scan_volume_write_summary(
    volume: CatalogVolume,
    expected_snapshot: TraceFileSnapshot | None = None,
    *,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
) -> VolumeWriteSummary:
    """Scan one raw CSV once over an optional half-open timestamp window."""

    _validate_timestamp_window(start_timestamp_us, end_timestamp_us)
    windowed = start_timestamp_us is not None or end_timestamp_us is not None
    try:
        before_stat = volume.trace_path.stat()
        expected_identity = (
            _file_identity(before_stat)
            if expected_snapshot is None
            else _snapshot_tuple(expected_snapshot)
        )
        if (
            expected_snapshot is not None
            and expected_snapshot.path != volume.trace_path.resolve()
        ):
            raise VolumeCsvError(
                f"trace snapshot path differs for {volume.volume_id}"
            )
        if _file_identity(before_stat) != expected_identity:
            raise VolumeCsvError(
                f"source trace changed before scan: {volume.trace_path}"
            )
        digest = hashlib.sha256()
        stats = VolumeStats()
        with volume.trace_path.open("rb") as handle:
            opened_stat = os.fstat(handle.fileno())
            if _file_identity(opened_stat) != expected_identity:
                raise VolumeCsvError(
                    f"source trace changed before scan: {volume.trace_path}"
                )
            for _ in iter_parsed_volume_writes(
                volume,
                stats,
                _hashed_text_lines(handle, digest),
                require_single_chunk=False,
                start_timestamp_us=start_timestamp_us,
                end_timestamp_us=end_timestamp_us,
            ):
                pass
            scanned_stat = os.fstat(handle.fileno())
            if _file_identity(scanned_stat) != expected_identity:
                raise VolumeCsvError(
                    f"source trace changed during scan: {volume.trace_path}"
                )
        after_stat = volume.trace_path.stat()
    except OSError as exc:
        raise VolumeCsvError(f"cannot scan trace {volume.trace_path}") from exc
    if _file_identity(after_stat) != expected_identity:
        raise VolumeCsvError(
            f"source trace changed during scan: {volume.trace_path}"
        )
    return VolumeWriteSummary(
        compact_volume_id=volume.compact_volume_id,
        volume_id=volume.volume_id,
        disk_size_gb=volume.disk_size_gb,
        write_request_count=stats.write_requests,
        first_write_timestamp_us=stats.first_write_timestamp_us,
        last_write_timestamp_us=stats.last_write_timestamp_us,
        total_write_bytes=stats.total_write_bytes,
        adjacent_timestamp_regression_count=(
            stats.adjacent_timestamp_regression_count
        ),
        source_write_request_count=(
            stats.source_write_requests if windowed else stats.write_requests
        ),
        source_write_bytes=(
            stats.source_write_bytes if windowed else stats.total_write_bytes
        ),
        before_start_write_request_count=stats.before_start_write_requests,
        before_start_write_bytes=stats.before_start_write_bytes,
        at_or_after_end_write_request_count=(
            stats.at_or_after_end_write_requests
        ),
        at_or_after_end_write_bytes=stats.at_or_after_end_write_bytes,
        source_identity=_trace_identity(
            volume.trace_path,
            scanned_stat,
            digest.hexdigest(),
        ),
    )
