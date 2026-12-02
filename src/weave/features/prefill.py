#!/usr/bin/env python3
"""Versioned, stream-readable prefill index for 4 KiB simulator warmup.

The index stores the exact unique logical blocks observed by feature
extraction as sorted, maximally coalesced extents.  Disk identifiers are JSON
encoded, so arbitrary Unicode and control characters cannot corrupt framing.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional


PREFILL_INDEX_SCHEMA = "wasp-prefill-index-v1"
PREFILL_INDEX_SUFFIX = ".prefill4k.jsonl"
PREFILL_HEADER_PREFIX = f"# {PREFILL_INDEX_SCHEMA} "
ANALYSIS_STREAM_FINGERPRINT_SCHEMA = "wasp-analysis-stream-v1"


@dataclass(frozen=True)
class _FileStatIdentity:
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


_FILE_SHA256_CACHE: dict[str, tuple[_FileStatIdentity, str]] = {}
_FILE_SHA256_CACHE_LOCK = threading.Lock()
_FILE_SHA256_CACHE_MAX_ENTRIES = 4096


@dataclass(frozen=True)
class PrefillExtent:
    """One half-open logical-block extent ``[start_lba, start_lba+length)``."""

    disk_id: str
    start_lba: int
    length: int


@dataclass(frozen=True)
class PrefillIndexHeader:
    schema_version: str
    block_size_bytes: int
    window_size_seconds: int
    analysis_time_start: str
    analysis_time_end: str
    unique_vbas: int
    extent_count: int
    analysis_stream_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "block_size_bytes": self.block_size_bytes,
            "window_size_seconds": self.window_size_seconds,
            "analysis_time_start": self.analysis_time_start,
            "analysis_time_end": self.analysis_time_end,
            "unique_vbas": self.unique_vbas,
            "extent_count": self.extent_count,
            "analysis_stream_sha256": self.analysis_stream_sha256,
        }

    @classmethod
    def from_dict(cls, payload: object) -> "PrefillIndexHeader":
        if not isinstance(payload, dict):
            raise ValueError("prefill header must be a JSON object")
        try:
            header = cls(
                schema_version=str(payload["schema_version"]),
                block_size_bytes=int(payload["block_size_bytes"]),
                window_size_seconds=int(payload["window_size_seconds"]),
                analysis_time_start=str(payload["analysis_time_start"]),
                analysis_time_end=str(payload["analysis_time_end"]),
                unique_vbas=int(payload["unique_vbas"]),
                extent_count=int(payload["extent_count"]),
                analysis_stream_sha256=str(
                    payload["analysis_stream_sha256"]
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("prefill header is missing required fields") from exc
        _validate_header(header)
        return header


class AnalysisStreamFingerprint:
    """Canonical SHA-256 of the requests accepted by the analysis window."""

    def __init__(self, block_size_bytes: int):
        if block_size_bytes <= 0:
            raise ValueError("block_size_bytes must be positive")
        self._digest = hashlib.sha256()
        self._digest.update(
            (ANALYSIS_STREAM_FINGERPRINT_SCHEMA + "\0").encode("ascii")
        )
        self._digest.update(struct.pack(">Q", block_size_bytes))

    def update(
        self,
        *,
        timestamp_iso: str,
        disk_id: str,
        lba: int,
        length: int,
        source_sequence: Optional[int],
        fragment_index: int,
    ) -> None:
        """Add one semantic temp record with unambiguous length framing."""
        if lba < 0 or length < 0:
            raise ValueError("stream record lba/length must be non-negative")
        record = json.dumps(
            [
                timestamp_iso,
                disk_id,
                lba,
                length,
                source_sequence,
                fragment_index,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self._digest.update(struct.pack(">Q", len(record)))
        self._digest.update(record)

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def prefill_index_path_for_temp(temp_path: Path | str) -> Path:
    """Return the deterministic sidecar path next to a segment temp file."""
    path = Path(temp_path)
    if path.suffix == ".tmp":
        return path.with_name(path.stem + PREFILL_INDEX_SUFFIX)
    return path.with_name(path.name + PREFILL_INDEX_SUFFIX)


def _file_stat_identity(stat_result: os.stat_result) -> _FileStatIdentity:
    return _FileStatIdentity(
        device=stat_result.st_dev,
        inode=stat_result.st_ino,
        size=stat_result.st_size,
        mtime_ns=stat_result.st_mtime_ns,
        ctime_ns=stat_result.st_ctime_ns,
    )


def file_sha256(path: Path | str) -> str:
    """Return a content digest with a process-local, stat-keyed cache.

    The identity includes inode, size, mtime, and ctime, so replacing a path
    or rewriting same-sized content invalidates the cache.  A file that
    changes during the scan is rejected instead of caching a mixed digest.
    """
    resolved_path = Path(path).resolve()
    cache_key = str(resolved_path)
    digest = hashlib.sha256()
    with open(resolved_path, "rb") as handle:
        before = _file_stat_identity(os.fstat(handle.fileno()))
        with _FILE_SHA256_CACHE_LOCK:
            cached = _FILE_SHA256_CACHE.get(cache_key)
        if cached is not None and cached[0] == before:
            return cached[1]
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        after = _file_stat_identity(os.fstat(handle.fileno()))
    if before != after:
        raise ValueError(f"file changed while hashing: {resolved_path}")

    value = digest.hexdigest()
    with _FILE_SHA256_CACHE_LOCK:
        _FILE_SHA256_CACHE[cache_key] = (after, value)
        while len(_FILE_SHA256_CACHE) > _FILE_SHA256_CACHE_MAX_ENTRIES:
            oldest_key = next(iter(_FILE_SHA256_CACHE))
            del _FILE_SHA256_CACHE[oldest_key]
    return value


def _validate_sha256(value: str, field_name: str) -> None:
    if len(value) != 64:
        raise ValueError(f"{field_name} must contain a SHA-256 hex digest")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} must contain a SHA-256 hex digest"
        ) from exc


def _validate_header(header: PrefillIndexHeader) -> None:
    if header.schema_version != PREFILL_INDEX_SCHEMA:
        raise ValueError(
            "unsupported prefill schema: "
            f"{header.schema_version!r}"
        )
    if header.block_size_bytes != 4096:
        raise ValueError(
            "prefill index only supports 4 KiB blocks, got "
            f"{header.block_size_bytes}"
        )
    if header.window_size_seconds <= 0:
        raise ValueError("window_size_seconds must be positive")
    if header.unique_vbas < 0 or header.extent_count < 0:
        raise ValueError("prefill counts must be non-negative")
    _validate_sha256(
        header.analysis_stream_sha256,
        "analysis_stream_sha256",
    )


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=isinstance(payload, dict),
        )
        + "\n"
    ).encode("utf-8")


def _new_temp_path(parent: Path, prefix: str) -> Path:
    descriptor, raw_path = tempfile.mkstemp(
        prefix=prefix,
        suffix=".tmp",
        dir=parent,
    )
    os.close(descriptor)
    return Path(raw_path)


def write_prefill_index(
    output_path: Path | str,
    extents: Iterable[PrefillExtent],
    *,
    block_size_bytes: int,
    window_size_seconds: int,
    analysis_time_start: str,
    analysis_time_end: str,
    unique_vbas: int,
    analysis_stream_sha256: str,
) -> tuple[PrefillIndexHeader, str]:
    """Atomically write an index and return ``(header, file_sha256)``.

    ``extents`` must already be sorted by ``(disk_id, start_lba)`` and
    maximally coalesced.  Streaming the body through a temporary file avoids
    materialising a second structure proportional to WSS.
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    body_path = _new_temp_path(output.parent, f".{output.name}.body-")
    final_path = _new_temp_path(output.parent, f".{output.name}.write-")
    extent_count = 0
    counted_vbas = 0
    previous: Optional[PrefillExtent] = None
    try:
        with open(body_path, "wb") as body:
            for extent in extents:
                _validate_extent_order(extent, previous)
                body.write(_json_bytes([
                    extent.disk_id,
                    extent.start_lba,
                    extent.length,
                ]))
                extent_count += 1
                counted_vbas += extent.length
                previous = extent

        if counted_vbas != unique_vbas:
            raise ValueError(
                "prefill unique VBA mismatch: "
                f"expected {unique_vbas}, extents contain {counted_vbas}"
            )
        header = PrefillIndexHeader(
            schema_version=PREFILL_INDEX_SCHEMA,
            block_size_bytes=block_size_bytes,
            window_size_seconds=window_size_seconds,
            analysis_time_start=analysis_time_start,
            analysis_time_end=analysis_time_end,
            unique_vbas=unique_vbas,
            extent_count=extent_count,
            analysis_stream_sha256=analysis_stream_sha256,
        )
        _validate_header(header)

        digest = hashlib.sha256()
        with open(final_path, "wb") as destination:
            header_bytes = (
                PREFILL_HEADER_PREFIX.encode("ascii")
                + _json_bytes(header.to_dict())
            )
            destination.write(header_bytes)
            digest.update(header_bytes)
            with open(body_path, "rb") as body:
                for chunk in iter(lambda: body.read(1024 * 1024), b""):
                    destination.write(chunk)
                    digest.update(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(final_path, output)
        return header, digest.hexdigest()
    finally:
        for temporary in (body_path, final_path):
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def read_prefill_index_header(path: Path | str) -> PrefillIndexHeader:
    with open(path, "r", encoding="utf-8") as handle:
        first_line = handle.readline()
    if not first_line.startswith(PREFILL_HEADER_PREFIX):
        raise ValueError(f"invalid prefill header in {path}")
    try:
        payload = json.loads(first_line[len(PREFILL_HEADER_PREFIX):])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid prefill header JSON in {path}") from exc
    return PrefillIndexHeader.from_dict(payload)


def _parse_extent(line: str, path: Path, line_number: int) -> PrefillExtent:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid prefill extent JSON at {path}:{line_number}"
        ) from exc
    if (
        not isinstance(payload, list)
        or len(payload) != 3
        or not isinstance(payload[0], str)
        or isinstance(payload[1], bool)
        or not isinstance(payload[1], int)
        or isinstance(payload[2], bool)
        or not isinstance(payload[2], int)
    ):
        raise ValueError(
            f"invalid prefill extent at {path}:{line_number}"
        )
    return PrefillExtent(payload[0], payload[1], payload[2])


def _validate_extent_order(
    extent: PrefillExtent,
    previous: Optional[PrefillExtent],
) -> None:
    if extent.start_lba < 0 or extent.length <= 0:
        raise ValueError("prefill extent start must be >= 0 and length > 0")
    if previous is None:
        return
    if extent.disk_id < previous.disk_id:
        raise ValueError("prefill extents are not sorted by disk_id")
    if extent.disk_id == previous.disk_id:
        previous_end = previous.start_lba + previous.length
        if extent.start_lba <= previous_end:
            reason = (
                "overlap"
                if extent.start_lba < previous_end
                else "adjacent extents must be coalesced"
            )
            raise ValueError(f"invalid prefill extent order: {reason}")


def iter_prefill_extents(path: Path | str) -> Iterator[PrefillExtent]:
    """Stream extents while validating order, coalescing, and final counts."""
    index_path = Path(path)
    header = read_prefill_index_header(index_path)
    previous: Optional[PrefillExtent] = None
    extent_count = 0
    unique_vbas = 0
    with open(index_path, "r", encoding="utf-8") as handle:
        handle.readline()
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                raise ValueError(
                    f"blank line in prefill index at "
                    f"{index_path}:{line_number}"
                )
            extent = _parse_extent(line, index_path, line_number)
            _validate_extent_order(extent, previous)
            extent_count += 1
            unique_vbas += extent.length
            previous = extent
            yield extent
    if extent_count != header.extent_count:
        raise ValueError(
            "prefill extent count mismatch: "
            f"header={header.extent_count}, body={extent_count}"
        )
    if unique_vbas != header.unique_vbas:
        raise ValueError(
            "prefill unique VBA mismatch: "
            f"header={header.unique_vbas}, body={unique_vbas}"
        )


def validate_prefill_index(
    path: Path | str,
    *,
    expected_sha256: Optional[str] = None,
    expected_stream_sha256: Optional[str] = None,
    expected_unique_vbas: Optional[int] = None,
    expected_extent_count: Optional[int] = None,
    expected_block_size_bytes: Optional[int] = None,
    expected_window_size_seconds: Optional[int] = None,
    expected_time_start: Optional[str] = None,
    expected_time_end: Optional[str] = None,
) -> PrefillIndexHeader:
    """Fully validate an index and optional profile-provided expectations."""
    index_path = Path(path)
    header = read_prefill_index_header(index_path)
    if expected_sha256 is not None:
        _validate_sha256(expected_sha256, "expected_sha256")
        actual = file_sha256(index_path)
        if actual != expected_sha256:
            raise ValueError(
                f"prefill SHA-256 mismatch for {index_path}: "
                f"expected {expected_sha256}, got {actual}"
            )
    expected_fields = (
        (
            "analysis_stream_sha256",
            expected_stream_sha256,
            header.analysis_stream_sha256,
        ),
        ("unique_vbas", expected_unique_vbas, header.unique_vbas),
        ("extent_count", expected_extent_count, header.extent_count),
        (
            "block_size_bytes",
            expected_block_size_bytes,
            header.block_size_bytes,
        ),
        (
            "window_size_seconds",
            expected_window_size_seconds,
            header.window_size_seconds,
        ),
        (
            "analysis_time_start",
            expected_time_start,
            header.analysis_time_start,
        ),
        (
            "analysis_time_end",
            expected_time_end,
            header.analysis_time_end,
        ),
    )
    for name, expected, actual in expected_fields:
        if expected is not None and expected != actual:
            raise ValueError(
                f"prefill {name} mismatch: expected {expected!r}, "
                f"got {actual!r}"
            )
    # Exhaustion triggers structural and count validation.
    for _ in iter_prefill_extents(index_path):
        pass
    return header
