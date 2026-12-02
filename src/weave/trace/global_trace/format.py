"""Versioned global-trace records, paths, and strict reader."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator, Mapping

from weave.trace.sources import CHUNK_SIZE_BYTES, RAW_SECTOR_SIZE_BYTES
from weave.trace.volume_csv import CHUNK_SIZE_SECTORS, VolumeCsvError, format_timestamp_us, parse_timestamp_us


GLOBAL_TRACE_SCHEMA = "wasp-global-trace-v1"
GLOBAL_TRACE_MANIFEST_SCHEMA = "wasp-global-trace-manifest-v2"
GLOBAL_TRACE_ARRIVALS_SCHEMA = "wasp-global-trace-arrivals-v1"
GLOBAL_TRACE_TIME_INDEX_SCHEMA = "wasp-global-trace-time-index-v1"
GLOBAL_TRACE_HEADER = (
    f"# {GLOBAL_TRACE_SCHEMA} timestamp_unit=microseconds "
    f"block_size_bytes={RAW_SECTOR_SIZE_BYTES} "
    f"chunk_size_sectors={CHUNK_SIZE_SECTORS}\n"
)
# Preserve the established global-build public error name while sharing the
# same contract error raised by the raw catalog/CSV layer it consumes.
GlobalTraceBuildError = VolumeCsvError


@dataclass(frozen=True)
class GlobalTraceRecord:
    """One complete 512 B write request in global chronological order."""

    timestamp_us: int
    compact_volume_id: int
    lba_sectors: int
    length_sectors: int


@dataclass(frozen=True)
class GlobalTraceArtifacts:
    """Paths published by one successful global-trace build."""

    trace_path: Path
    manifest_path: Path
    arrivals_path: Path
    time_index_path: Path


@dataclass(frozen=True)
class GlobalTraceVolumeManifestEntry:
    """One included Volume recorded by a global-trace manifest."""

    compact_volume_id: int
    volume_id: str
    disk_size_gb: int
    write_request_count: int
    first_write_timestamp_us: int | None


@dataclass(frozen=True)
class GlobalTraceManifest:
    """Validated global-trace artifact and cohort contract."""

    manifest_path: Path
    trace_path: Path
    arrivals_path: Path
    time_index_path: Path
    selection: str
    catalog_volume_count: int
    included_volume_count: int
    skipped_missing_volume_ids: tuple[str, ...]
    arrived_volume_count: int
    write_request_count: int
    first_write_timestamp_us: int | None
    last_write_timestamp_us: int | None
    block_size_bytes: int
    index_interval_seconds: int
    volumes: tuple[GlobalTraceVolumeManifestEntry, ...]


def artifact_paths(output_path: Path) -> GlobalTraceArtifacts:
    return GlobalTraceArtifacts(
        trace_path=output_path,
        manifest_path=Path(f"{output_path}.manifest.json"),
        arrivals_path=Path(f"{output_path}.arrivals.tsv"),
        time_index_path=Path(f"{output_path}.time-index.tsv"),
    )


def _manifest_integer(
    payload: Mapping[str, object],
    key: str,
    *,
    minimum: int = 0,
) -> int:
    value = payload.get(key)
    if type(value) is not int or value < minimum:
        raise GlobalTraceBuildError(
            f"global trace manifest field {key!r} must be an integer >= {minimum}"
        )
    return value


def _manifest_artifact_path(
    manifest_path: Path,
    artifacts: Mapping[str, object],
    key: str,
) -> Path:
    raw_name = artifacts.get(key)
    if not isinstance(raw_name, str) or not raw_name:
        raise GlobalTraceBuildError(
            f"global trace manifest has no {key} artifact"
        )
    if Path(raw_name).is_absolute():
        raise GlobalTraceBuildError(
            f"global trace manifest {key} artifact must be relative"
        )
    return (manifest_path.parent / raw_name).resolve()


def load_global_trace_manifest(
    path: Path | str,
    *,
    trace_path: Path | str | None = None,
    require_complete_catalog: bool = False,
    require_artifacts: bool = True,
) -> GlobalTraceManifest:
    """Load and validate the canonical global-trace manifest contract."""

    manifest_path = Path(path).resolve()
    try:
        raw_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GlobalTraceBuildError(
            f"cannot read global trace manifest {manifest_path}"
        ) from exc
    if not isinstance(raw_payload, dict):
        raise GlobalTraceBuildError("global trace manifest root must be an object")
    payload: Mapping[str, object] = raw_payload
    if payload.get("schema_version") != GLOBAL_TRACE_MANIFEST_SCHEMA:
        raise GlobalTraceBuildError("unsupported global trace manifest schema")
    if payload.get("trace_schema_version") != GLOBAL_TRACE_SCHEMA:
        raise GlobalTraceBuildError("unsupported global trace record schema")

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        raise GlobalTraceBuildError("global trace manifest has no artifact catalog")
    manifest_trace_path = _manifest_artifact_path(
        manifest_path, artifacts, "trace"
    )
    arrivals_path = _manifest_artifact_path(
        manifest_path, artifacts, "arrivals"
    )
    time_index_path = _manifest_artifact_path(
        manifest_path, artifacts, "time_index"
    )
    if trace_path is not None and Path(trace_path).resolve() != manifest_trace_path:
        raise GlobalTraceBuildError(
            "global trace path does not match manifest artifacts.trace: "
            f"{Path(trace_path).resolve()} != {manifest_trace_path}"
        )
    if require_artifacts:
        for artifact_path in (
            manifest_trace_path,
            arrivals_path,
            time_index_path,
        ):
            if not artifact_path.is_file():
                raise GlobalTraceBuildError(
                    "global trace manifest artifact does not exist: "
                    f"{artifact_path}"
                )
        try:
            with manifest_trace_path.open("rb") as handle:
                header = handle.readline()
        except OSError as exc:
            raise GlobalTraceBuildError(
                f"cannot read global trace {manifest_trace_path}"
            ) from exc
        if header != GLOBAL_TRACE_HEADER.encode("ascii"):
            raise GlobalTraceBuildError(
                "global trace header does not match the record schema"
            )

    catalog_volume_count = _manifest_integer(
        payload, "catalog_volume_count", minimum=1
    )
    included_volume_count = _manifest_integer(
        payload, "included_volume_count", minimum=1
    )
    skipped_missing_count = _manifest_integer(
        payload, "skipped_missing_count"
    )
    arrived_volume_count = _manifest_integer(payload, "arrived_volume_count")
    write_request_count = _manifest_integer(payload, "write_request_count")
    if included_volume_count + skipped_missing_count != catalog_volume_count:
        raise GlobalTraceBuildError(
            "global trace manifest Volume counts are inconsistent"
        )
    if arrived_volume_count > included_volume_count:
        raise GlobalTraceBuildError(
            "arrived Volume count exceeds included Volume count"
        )

    raw_missing = payload.get("skipped_missing_volumes")
    if (
        not isinstance(raw_missing, list)
        or any(not isinstance(item, str) or not item for item in raw_missing)
        or len(raw_missing) != skipped_missing_count
        or len(set(raw_missing)) != len(raw_missing)
    ):
        raise GlobalTraceBuildError(
            "global trace manifest skipped Volume list is inconsistent"
        )
    missing_volume_ids = tuple(raw_missing)
    expected_selection = (
        "all_catalog_volumes"
        if skipped_missing_count == 0
        else "available_catalog_volumes"
    )
    if payload.get("selection") != expected_selection:
        raise GlobalTraceBuildError(
            "global trace manifest selection is inconsistent"
        )
    if require_complete_catalog and skipped_missing_count:
        raise GlobalTraceBuildError(
            "global trace manifest does not include all catalog Volumes"
        )

    raw_volumes = payload.get("volumes")
    if not isinstance(raw_volumes, list) or len(raw_volumes) != included_volume_count:
        raise GlobalTraceBuildError(
            "global trace manifest included Volume list is inconsistent"
        )
    volumes: list[GlobalTraceVolumeManifestEntry] = []
    compact_ids: set[int] = set()
    volume_ids: set[str] = set()
    for item in raw_volumes:
        if not isinstance(item, dict) or item.get("status") != "included":
            raise GlobalTraceBuildError(
                "global trace manifest has a non-included Volume entry"
            )
        compact_id = item.get("compact_volume_id")
        volume_id = item.get("volume_id")
        disk_size_gb = item.get("disk_size_gb")
        if (
            type(compact_id) is not int
            or compact_id < 0
            or not isinstance(volume_id, str)
            or not volume_id
            or type(disk_size_gb) is not int
            or disk_size_gb <= 0
            or compact_id in compact_ids
            or volume_id in volume_ids
        ):
            raise GlobalTraceBuildError(
                "invalid or duplicate global trace Volume entry"
            )
        raw_count = item.get("write_request_count")
        raw_first = item.get("first_write_timestamp_us")
        if type(raw_count) is not int or raw_count < 0:
            raise GlobalTraceBuildError(
                "invalid per-Volume write request count in global trace manifest"
            )
        if raw_count == 0:
            if raw_first is not None:
                raise GlobalTraceBuildError(
                    "zero-write Volume has a first write timestamp"
                )
            first_for_volume = None
        else:
            if type(raw_first) is not int or raw_first < 0:
                raise GlobalTraceBuildError(
                    "write-bearing Volume lacks a valid first timestamp"
                )
            first_for_volume = raw_first
        if item.get("first_write_timestamp") != format_timestamp_us(
            first_for_volume
        ):
            raise GlobalTraceBuildError(
                "per-Volume first timestamp representations disagree"
            )
        volumes.append(GlobalTraceVolumeManifestEntry(
            compact_volume_id=compact_id,
            volume_id=volume_id,
            disk_size_gb=disk_size_gb,
            write_request_count=raw_count,
            first_write_timestamp_us=first_for_volume,
        ))
        compact_ids.add(compact_id)
        volume_ids.add(volume_id)

    first_timestamp_us = payload.get("first_write_timestamp_us")
    last_timestamp_us = payload.get("last_write_timestamp_us")
    if write_request_count == 0:
        if first_timestamp_us is not None or last_timestamp_us is not None:
            raise GlobalTraceBuildError(
                "empty global trace manifest has non-empty timestamp bounds"
            )
    else:
        if (
            type(first_timestamp_us) is not int
            or type(last_timestamp_us) is not int
            or first_timestamp_us < 0
            or last_timestamp_us < first_timestamp_us
        ):
            raise GlobalTraceBuildError(
                "global trace manifest timestamp bounds are invalid"
            )
    if payload.get("first_write_timestamp") != format_timestamp_us(
        first_timestamp_us
    ) or payload.get("last_write_timestamp") != format_timestamp_us(
        last_timestamp_us
    ):
        raise GlobalTraceBuildError(
            "global trace manifest timestamp representations disagree"
        )
    counted_requests = sum(entry.write_request_count for entry in volumes)
    counted_arrivals = sum(
        1 for entry in volumes if entry.write_request_count > 0
    )
    if counted_requests != write_request_count:
        raise GlobalTraceBuildError(
            "per-Volume and global write request counts disagree"
        )
    if counted_arrivals != arrived_volume_count:
        raise GlobalTraceBuildError(
            "per-Volume and global arrived Volume counts disagree"
        )
    write_bearing_firsts = [
        entry.first_write_timestamp_us
        for entry in volumes
        if entry.write_request_count > 0
    ]
    if write_request_count > 0 and (
        not write_bearing_firsts
        or min(write_bearing_firsts) != first_timestamp_us
        or any(
            value is None
            or value < first_timestamp_us
            or value > last_timestamp_us
            for value in write_bearing_firsts
        )
    ):
        raise GlobalTraceBuildError(
            "per-Volume first timestamps disagree with global bounds"
        )

    expected_contract: dict[str, object] = {
        "arrival_semantics": "first_write_request",
        "request_filter": "primitive == 1/write",
        "record_fields": [
            "timestamp_us",
            "compact_volume_id",
            "lba_sectors",
            "length_sectors",
        ],
        "timestamp_epoch": "1970-01-01 00:00:00 trace-local-naive",
        "timestamp_unit": "microseconds",
        "block_size_bytes": RAW_SECTOR_SIZE_BYTES,
        "chunk_size_bytes": CHUNK_SIZE_BYTES,
        "chunk_size_sectors": CHUNK_SIZE_SECTORS,
        "requests_cross_chunk_boundaries": False,
        "requests_expanded_to_4k": False,
        "ordering": [
            "timestamp_us",
            "compact_volume_id",
            "original_source_row_order",
        ],
    }
    for key, expected in expected_contract.items():
        if payload.get(key) != expected:
            raise GlobalTraceBuildError(
                f"global trace manifest field {key!r} violates the contract"
            )
    index_interval_seconds = _manifest_integer(
        payload, "index_interval_seconds", minimum=1
    )

    return GlobalTraceManifest(
        manifest_path=manifest_path,
        trace_path=manifest_trace_path,
        arrivals_path=arrivals_path,
        time_index_path=time_index_path,
        selection=expected_selection,
        catalog_volume_count=catalog_volume_count,
        included_volume_count=included_volume_count,
        skipped_missing_volume_ids=missing_volume_ids,
        arrived_volume_count=arrived_volume_count,
        write_request_count=write_request_count,
        first_write_timestamp_us=first_timestamp_us,
        last_write_timestamp_us=last_timestamp_us,
        block_size_bytes=RAW_SECTOR_SIZE_BYTES,
        index_interval_seconds=index_interval_seconds,
        volumes=tuple(volumes),
    )


def record_bytes(record: GlobalTraceRecord) -> bytes:
    return (
        f"{record.timestamp_us}\t{record.compact_volume_id}\t"
        f"{record.lba_sectors}\t{record.length_sectors}\n"
    ).encode("ascii")


def iter_global_trace(
    path: Path | str,
    *,
    byte_offset: int | None = None,
) -> Iterator[GlobalTraceRecord]:
    """Read a strict global trace while preserving its physical order."""

    trace_path = Path(path)
    with trace_path.open("rb") as handle:
        if handle.readline() != GLOBAL_TRACE_HEADER.encode("ascii"):
            raise GlobalTraceBuildError(
                f"invalid global trace header: {trace_path}"
            )
        if byte_offset is not None:
            if byte_offset < len(GLOBAL_TRACE_HEADER.encode("ascii")):
                raise GlobalTraceBuildError("global trace byte offset precedes records")
            handle.seek(byte_offset)
        previous_key: tuple[int, int] | None = None
        for line_number, raw_line in enumerate(handle, start=2):
            try:
                fields = raw_line.rstrip(b"\n").split(b"\t")
                if len(fields) != 4:
                    raise ValueError("expected four fields")
                record = GlobalTraceRecord(*map(int, fields))
                if (
                    record.timestamp_us < 0
                    or record.compact_volume_id < 0
                    or record.lba_sectors < 0
                    or record.length_sectors <= 0
                ):
                    raise ValueError("record contains an invalid value")
            except ValueError as exc:
                raise GlobalTraceBuildError(
                    f"invalid global trace record at {trace_path}:{line_number}"
                ) from exc
            key = (record.timestamp_us, record.compact_volume_id)
            if previous_key is not None and key < previous_key:
                raise GlobalTraceBuildError(
                    f"global trace is not sorted at {trace_path}:{line_number}"
                )
            previous_key = key
            yield record
