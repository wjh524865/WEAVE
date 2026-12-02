"""Bounded fan-in construction and publication of global traces."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from weave.trace.sources import CHUNK_SIZE_BYTES, RAW_SECTOR_SIZE_BYTES
from weave.trace.volume_csv import CatalogVolume, VolumeStats, load_catalog_entries, select_catalog_volumes
from weave.trace.global_trace.format import CHUNK_SIZE_SECTORS, GLOBAL_TRACE_ARRIVALS_SCHEMA, GLOBAL_TRACE_HEADER, GLOBAL_TRACE_MANIFEST_SCHEMA, GLOBAL_TRACE_SCHEMA, GLOBAL_TRACE_TIME_INDEX_SCHEMA, GlobalTraceArtifacts, GlobalTraceBuildError, GlobalTraceRecord, artifact_paths, format_timestamp_us, record_bytes
from weave.trace.global_trace.inputs import apply_trace_repairs, iter_volume_writes
from weave.trace.global_trace.runs import ProgressCallback, WRITE_BUFFER_BYTES, merge_iterators, merge_run_record_lines, merge_run_paths, write_run
from weave.trace.global_trace.source_prepare import SOURCE_PREP_MANIFEST_SCHEMA


@dataclass(frozen=True)
class _SourceRunSet:
    run_paths: tuple[Path, ...]
    stats_by_id: dict[int, VolumeStats]


@dataclass(frozen=True)
class _PublishedRunStats:
    record_count: int
    first_timestamp_us: int | None
    last_timestamp_us: int | None
    stats_by_id: dict[int, VolumeStats]


_RUN_PATH_RE = re.compile(r"stage-(\d{3})-run-(\d{6})\.trace$")
CPP_PUBLISH_STATS_SCHEMA = "wasp-global-trace-publish-stats-v1"


def _staging_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.writing")


def _path_contains(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_output_separation(
    *,
    artifacts: GlobalTraceArtifacts,
    catalog_path: Path,
    trace_dirs: Sequence[Path],
    catalog_entries: Sequence[CatalogVolume],
) -> None:
    published_paths = (
        artifacts.trace_path,
        artifacts.manifest_path,
        artifacts.arrivals_path,
        artifacts.time_index_path,
    )
    artifact_candidates = tuple(
        path.resolve()
        for path in (*published_paths, *map(_staging_path, published_paths))
    )
    source_paths = {
        catalog_path.resolve(),
        *(volume.trace_path.resolve() for volume in catalog_entries),
    }
    if any(path in source_paths for path in artifact_candidates):
        raise GlobalTraceBuildError(
            "global trace output artifacts must not overwrite the catalog "
            "or a source trace"
        )
    source_roots = tuple(path.resolve() for path in trace_dirs)
    if any(
        _path_contains(source_root, path)
        for source_root in source_roots
        for path in artifact_candidates
    ):
        raise GlobalTraceBuildError(
            "global trace output artifacts must be outside the trace directory"
        )


def _validate_repair_dir_ready(repair_dir: Path) -> None:
    report = repair_dir / "source-prep.manifest.json"
    if not report.is_file():
        raise GlobalTraceBuildError(
            f"repair directory lacks source preparation report: {report}"
        )
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GlobalTraceBuildError(
            f"invalid source preparation report: {report}"
        ) from exc
    if not isinstance(payload, dict):
        raise GlobalTraceBuildError(
            f"invalid source preparation report: {report}"
        )
    if payload.get("schema_version") != SOURCE_PREP_MANIFEST_SCHEMA:
        raise GlobalTraceBuildError(
            f"unsupported source preparation report schema: {report}"
        )
    if payload.get("repair_complete") is not True:
        raise GlobalTraceBuildError(
            f"repair directory is not complete; run repair first: {report}"
        )


def _ensure_artifacts_available(
    artifacts: GlobalTraceArtifacts,
    *,
    overwrite: bool,
) -> None:
    existing = [
        path
        for path in (
            artifacts.trace_path,
            artifacts.manifest_path,
            artifacts.arrivals_path,
            artifacts.time_index_path,
        )
        if path.exists()
    ]
    invalid = [path for path in existing if not path.is_file()]
    if invalid:
        raise GlobalTraceBuildError(
            "global trace artifact path is not a file: "
            + ", ".join(str(path) for path in invalid)
        )
    if existing and not overwrite:
        raise GlobalTraceBuildError(
            "global trace artifacts already exist; pass overwrite=True: "
            + ", ".join(str(path) for path in existing)
        )


def _volume_manifest(
    volumes: Sequence[CatalogVolume],
    stats_by_id: dict[int, VolumeStats],
) -> list[dict[str, object]]:
    payload = []
    for volume in volumes:
        stats = stats_by_id[volume.compact_volume_id]
        payload.append({
            "compact_volume_id": volume.compact_volume_id,
            "volume_id": volume.volume_id,
            "disk_size_gb": volume.disk_size_gb,
            "status": "included",
            "write_request_count": stats.write_requests,
            "first_write_timestamp_us": stats.first_write_timestamp_us,
            "first_write_timestamp": format_timestamp_us(
                stats.first_write_timestamp_us
            ),
        })
    return payload


def _write_progress_count(path: Path, count: int) -> None:
    path.write_text(str(count), encoding="ascii")


def _read_progress_count(path: Path) -> int | None:
    try:
        value = path.read_text(encoding="ascii").strip()
        return int(value) if value else None
    except (OSError, ValueError):
        return None


def _build_source_group(
    *,
    group_index: int,
    run_path: Path,
    progress_path: Path,
    group: tuple[CatalogVolume, ...],
    progress_every_requests: int,
    direct_progress: ProgressCallback | None = None,
) -> tuple[Path, dict[int, VolumeStats], int]:
    stats_by_id = {
        volume.compact_volume_id: VolumeStats()
        for volume in group
    }

    def publish_progress(event: dict[str, object]) -> None:
        _write_progress_count(
            progress_path,
            int(event.get("write_requests", 0)),
        )
        if direct_progress is not None and not event.get("complete"):
            direct_progress(event)

    record_count = write_run(
        run_path,
        merge_iterators([
            iter_volume_writes(volume, stats_by_id[volume.compact_volume_id])
            for volume in group
        ]),
        progress=publish_progress,
        phase=f"source-group-{group_index}",
        progress_every_requests=progress_every_requests,
    )
    if record_count != sum(stats.write_requests for stats in stats_by_id.values()):
        run_path.unlink(missing_ok=True)
        raise GlobalTraceBuildError(
            f"source group {group_index} record count mismatch"
        )
    return run_path, stats_by_id, record_count


def _report_source_complete(
    *,
    group_index: int,
    record_count: int,
    progress: ProgressCallback | None,
) -> None:
    if progress is not None:
        progress({
            "phase": f"source-group-{group_index}",
            "write_requests": record_count,
            "complete": True,
        })


def _build_source_runs(
    *,
    volumes: Sequence[CatalogVolume],
    fan_in: int,
    source_workers: int,
    work_dir: Path,
    progress: ProgressCallback | None,
    progress_every_requests: int,
) -> _SourceRunSet:
    groups = [
        tuple(volumes[start:start + fan_in])
        for start in range(0, len(volumes), fan_in)
    ]
    if not groups:
        return _SourceRunSet(run_paths=(), stats_by_id={})

    run_paths = [
        work_dir / f"stage-000-run-{group_index:06d}.trace"
        for group_index in range(len(groups))
    ]
    progress_paths = [
        work_dir / f"source-group-{group_index:06d}.progress"
        for group_index in range(len(groups))
    ]
    stats_by_id: dict[int, VolumeStats] = {}
    record_counts: dict[int, int] = {}

    if source_workers == 1 or len(groups) == 1:
        for group_index, group in enumerate(groups):
            run_path, stats, record_count = _build_source_group(
                group_index=group_index,
                run_path=run_paths[group_index],
                progress_path=progress_paths[group_index],
                group=group,
                progress_every_requests=progress_every_requests,
                direct_progress=progress,
            )
            stats_by_id.update(stats)
            record_counts[group_index] = record_count
            _report_source_complete(
                group_index=group_index,
                record_count=record_count,
                progress=progress,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(source_workers, len(groups))) as executor:
            future_to_group = {
                executor.submit(
                    _build_source_group,
                    group_index=group_index,
                    run_path=run_paths[group_index],
                    progress_path=progress_paths[group_index],
                    group=group,
                    progress_every_requests=progress_every_requests,
                ): group_index
                for group_index, group in enumerate(groups)
            }
            pending = set(future_to_group)
            last_reported = {index: -1 for index in range(len(groups))}
            first_error: Exception | None = None
            while pending:
                done, pending = wait(
                    pending,
                    timeout=1.0,
                    return_when=FIRST_COMPLETED,
                )
                if progress is not None:
                    for group_index, progress_path in enumerate(progress_paths):
                        count = _read_progress_count(progress_path)
                        if count is not None and count != last_reported[group_index]:
                            progress({
                                "phase": f"source-group-{group_index}",
                                "write_requests": count,
                            })
                            last_reported[group_index] = count
                for future in sorted(done, key=lambda item: future_to_group[item]):
                    try:
                        _, stats, record_count = future.result()
                    except Exception as error:
                        if first_error is None:
                            first_error = error
                            for outstanding in pending:
                                outstanding.cancel()
                        continue
                    group_index = future_to_group[future]
                    stats_by_id.update(stats)
                    record_counts[group_index] = record_count
                    _report_source_complete(
                        group_index=group_index,
                        record_count=record_count,
                        progress=progress,
                    )
            if first_error is not None:
                raise first_error

    return _SourceRunSet(
        run_paths=tuple(run_paths),
        stats_by_id=stats_by_id,
    )


def _encoded_global_records(
    records: Iterable[GlobalTraceRecord],
) -> Iterator[tuple[int, int, bytes]]:
    for record in records:
        yield (
            record.timestamp_us,
            record.compact_volume_id,
            record_bytes(record),
        )


def _build_manifest(
    *,
    artifacts: GlobalTraceArtifacts,
    volumes: Sequence[CatalogVolume],
    stats_by_id: dict[int, VolumeStats],
    catalog_volume_count: int,
    missing_volume_ids: Sequence[str],
    record_count: int,
    first_timestamp_us: int | None,
    last_timestamp_us: int | None,
    index_interval_seconds: int,
    publish_mode: str,
    source_merge_mode: str,
) -> dict[str, object]:
    return {
        "schema_version": GLOBAL_TRACE_MANIFEST_SCHEMA,
        "trace_schema_version": GLOBAL_TRACE_SCHEMA,
        "selection": (
            "available_catalog_volumes"
            if missing_volume_ids
            else "all_catalog_volumes"
        ),
        "catalog_volume_count": catalog_volume_count,
        "included_volume_count": len(volumes),
        "skipped_missing_count": len(missing_volume_ids),
        "skipped_missing_volumes": list(missing_volume_ids),
        "arrived_volume_count": sum(
            1
            for stats in stats_by_id.values()
            if stats.write_requests > 0
        ),
        "write_request_count": record_count,
        "first_write_timestamp_us": first_timestamp_us,
        "first_write_timestamp": format_timestamp_us(first_timestamp_us),
        "last_write_timestamp_us": last_timestamp_us,
        "last_write_timestamp": format_timestamp_us(last_timestamp_us),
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
        "publish_mode": publish_mode,
        "source_merge_mode": source_merge_mode,
        "ordering": [
            "timestamp_us",
            "compact_volume_id",
            "original_source_row_order",
        ],
        "index_interval_seconds": index_interval_seconds,
        "artifacts": {
            "trace": artifacts.trace_path.name,
            "arrivals": artifacts.arrivals_path.name,
            "time_index": artifacts.time_index_path.name,
        },
        "volumes": _volume_manifest(volumes, stats_by_id),
    }


def _write_final_artifacts(
    *,
    records: Iterable[tuple[int, int, bytes]],
    artifacts: GlobalTraceArtifacts,
    volumes: Sequence[CatalogVolume],
    stats_by_id: dict[int, VolumeStats],
    catalog_volume_count: int,
    missing_volume_ids: Sequence[str],
    index_interval_seconds: int,
    progress: ProgressCallback | None,
    progress_every_requests: int,
    direct_output: bool,
    source_merge_mode: str,
) -> None:
    trace_staging = _staging_path(artifacts.trace_path)
    arrivals_staging = _staging_path(artifacts.arrivals_path)
    time_index_staging = _staging_path(artifacts.time_index_path)
    manifest_staging = _staging_path(artifacts.manifest_path)
    trace_output = artifacts.trace_path if direct_output else trace_staging
    staging_paths = [arrivals_staging, time_index_staging, manifest_staging]
    if not direct_output:
        staging_paths.append(trace_staging)
    for path in staging_paths:
        path.unlink(missing_ok=True)
    if direct_output:
        trace_staging.unlink(missing_ok=True)
        artifacts.manifest_path.unlink(missing_ok=True)
        artifacts.trace_path.unlink(missing_ok=True)

    interval_us = index_interval_seconds * 1_000_000
    first_timestamp_us: int | None = None
    last_timestamp_us: int | None = None
    first_record_by_volume: dict[int, tuple[int, int, int]] = {}
    record_count = 0
    last_index_bucket: int | None = None
    trace_buffer = bytearray()
    committed = False

    try:
        with (
            trace_output.open("wb", buffering=1024 * 1024) as trace_handle,
            arrivals_staging.open("w", encoding="utf-8", newline="") as arrivals,
            time_index_staging.open(
                "w", encoding="utf-8", newline=""
            ) as time_index,
        ):
            header = GLOBAL_TRACE_HEADER.encode("ascii")
            trace_handle.write(header)
            trace_offset = len(header)
            arrivals.write(f"# {GLOBAL_TRACE_ARRIVALS_SCHEMA}\n")
            arrivals.write(
                "compact_volume_id\tfirst_write_timestamp_us\t"
                "first_record_index\tbyte_offset\n"
            )
            time_index.write(f"# {GLOBAL_TRACE_TIME_INDEX_SCHEMA}\n")
            time_index.write(
                "bucket_start_us\tfirst_timestamp_us\t"
                "record_index\tbyte_offset\n"
            )

            for timestamp_us, compact_volume_id, encoded in records:
                byte_offset = trace_offset
                if compact_volume_id not in first_record_by_volume:
                    first_record_by_volume[compact_volume_id] = (
                        timestamp_us,
                        record_count,
                        byte_offset,
                    )
                    arrivals.write(
                        f"{compact_volume_id}\t{timestamp_us}\t"
                        f"{record_count}\t{byte_offset}\n"
                    )
                bucket = (timestamp_us // interval_us) * interval_us
                if bucket != last_index_bucket:
                    time_index.write(
                        f"{bucket}\t{timestamp_us}\t"
                        f"{record_count}\t{byte_offset}\n"
                    )
                    last_index_bucket = bucket
                trace_buffer.extend(encoded)
                trace_offset += len(encoded)
                if len(trace_buffer) >= WRITE_BUFFER_BYTES:
                    trace_handle.write(trace_buffer)
                    trace_buffer.clear()
                record_count += 1
                if first_timestamp_us is None:
                    first_timestamp_us = timestamp_us
                last_timestamp_us = timestamp_us
                if (
                    progress is not None
                    and record_count % progress_every_requests == 0
                ):
                    progress({
                        "phase": "publish",
                        "write_requests": record_count,
                    })
            if trace_buffer:
                trace_handle.write(trace_buffer)
                trace_buffer.clear()

        expected_count = sum(stats.write_requests for stats in stats_by_id.values())
        if record_count != expected_count:
            raise GlobalTraceBuildError(
                f"final record count mismatch: expected={expected_count}, "
                f"actual={record_count}"
            )
        for compact_id, stats in stats_by_id.items():
            first_record = first_record_by_volume.get(compact_id)
            if stats.write_requests == 0:
                if first_record is not None:
                    raise GlobalTraceBuildError(
                        f"zero-write volume {compact_id} appears in output"
                    )
                continue
            if (
                first_record is None
                or first_record[0] != stats.first_write_timestamp_us
            ):
                raise GlobalTraceBuildError(
                    f"arrival index mismatch for compact volume {compact_id}"
                )

        manifest = _build_manifest(
            artifacts=artifacts,
            volumes=volumes,
            stats_by_id=stats_by_id,
            catalog_volume_count=catalog_volume_count,
            missing_volume_ids=missing_volume_ids,
            record_count=record_count,
            first_timestamp_us=first_timestamp_us,
            last_timestamp_us=last_timestamp_us,
            index_interval_seconds=index_interval_seconds,
            publish_mode=(
                "direct_output"
                if direct_output
                else "staged_replace"
            ),
            source_merge_mode=source_merge_mode,
        )
        manifest_staging.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )

        artifacts.manifest_path.unlink(missing_ok=True)
        if not direct_output:
            trace_staging.replace(artifacts.trace_path)
        arrivals_staging.replace(artifacts.arrivals_path)
        time_index_staging.replace(artifacts.time_index_path)
        manifest_staging.replace(artifacts.manifest_path)
        committed = True
        if progress is not None:
            progress({
                "phase": "publish",
                "write_requests": record_count,
                "complete": True,
            })
    except BaseException:
        for path in staging_paths:
            path.unlink(missing_ok=True)
        if direct_output and not committed:
            artifacts.trace_path.unlink(missing_ok=True)
        raise


def _merge_all_runs(
    runs: Sequence[Path],
    *,
    fan_in: int,
    work_dir: Path,
    progress: ProgressCallback | None,
    progress_every_requests: int,
) -> Iterator[GlobalTraceRecord]:
    current_runs = list(runs)
    stage = 1
    previous_intermediate: list[Path] = []
    transient_paths: set[Path] = set()
    try:
        while len(current_runs) > fan_in:
            next_runs: list[Path] = []
            for group_index, start in enumerate(range(0, len(current_runs), fan_in)):
                group = current_runs[start:start + fan_in]
                run_path = work_dir / f"stage-{stage:03d}-run-{group_index:06d}.trace"
                write_run(
                    run_path,
                    merge_run_paths(group),
                    progress=progress,
                    phase=f"merge-stage-{stage}-group-{group_index}",
                    progress_every_requests=progress_every_requests,
                )
                transient_paths.add(run_path)
                next_runs.append(run_path)
            for path in previous_intermediate:
                path.unlink(missing_ok=True)
                transient_paths.discard(path)
            previous_intermediate = next_runs
            current_runs = next_runs
            stage += 1
        yield from merge_run_paths(current_runs)
    finally:
        for path in transient_paths:
            path.unlink(missing_ok=True)


def _validate_low_space_fd_limit(source_count: int) -> None:
    """Fail early when a low-space build cannot open every source at once."""

    if source_count <= 0:
        return
    try:
        import resource
    except ImportError:
        return
    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit == resource.RLIM_INFINITY:
        return
    required = source_count + 16
    if soft_limit < required:
        raise GlobalTraceBuildError(
            "low-space global trace build needs to open every included "
            f"Volume trace at once ({source_count} sources); current file "
            f"descriptor limit is {soft_limit}. Raise it to at least "
            f"{required} with ulimit -n, or rerun without --low-space."
        )


def _select_latest_run_stage(runs_dir: Path) -> tuple[Path, ...]:
    stages: dict[int, list[tuple[int, Path]]] = {}
    try:
        children = list(runs_dir.iterdir())
    except OSError as exc:
        raise GlobalTraceBuildError(f"cannot list runs directory: {runs_dir}") from exc
    for path in children:
        if not path.is_file():
            continue
        match = _RUN_PATH_RE.fullmatch(path.name)
        if match is None:
            continue
        stage = int(match.group(1))
        run_index = int(match.group(2))
        stages.setdefault(stage, []).append((run_index, path))
    if not stages:
        raise GlobalTraceBuildError(
            f"runs directory contains no stage run files: {runs_dir}"
        )
    latest_stage = max(stages)
    return tuple(path for _, path in sorted(stages[latest_stage]))


def _parse_optional_timestamp(value: str, *, label: str) -> int | None:
    if value == "":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise GlobalTraceBuildError(f"invalid timestamp in C++ stats: {label}") from exc
    if parsed < 0:
        raise GlobalTraceBuildError(f"invalid timestamp in C++ stats: {label}")
    return parsed


def _read_cpp_publish_stats(
    path: Path,
    volumes: Sequence[CatalogVolume],
) -> _PublishedRunStats:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise GlobalTraceBuildError(f"cannot read C++ publish stats: {path}") from exc
    if not lines or lines[0] != f"# {CPP_PUBLISH_STATS_SCHEMA}":
        raise GlobalTraceBuildError(f"invalid C++ publish stats schema: {path}")

    stats_by_id = {
        volume.compact_volume_id: VolumeStats()
        for volume in volumes
    }
    known_ids = set(stats_by_id)
    seen_ids: set[int] = set()
    record_count: int | None = None
    first_timestamp_us: int | None = None
    last_timestamp_us: int | None = None

    for line_number, line in enumerate(lines[1:], start=2):
        fields = line.split("\t")
        if not fields or fields == [""]:
            continue
        if fields[0] == "record_count":
            if len(fields) != 2 or record_count is not None:
                raise GlobalTraceBuildError(
                    f"invalid record_count in C++ stats at {path}:{line_number}"
                )
            try:
                record_count = int(fields[1])
            except ValueError as exc:
                raise GlobalTraceBuildError(
                    f"invalid record_count in C++ stats at {path}:{line_number}"
                ) from exc
            if record_count < 0:
                raise GlobalTraceBuildError(
                    f"negative record_count in C++ stats at {path}:{line_number}"
                )
        elif fields[0] == "first_write_timestamp_us":
            if len(fields) != 2:
                raise GlobalTraceBuildError(
                    f"invalid first timestamp in C++ stats at {path}:{line_number}"
                )
            first_timestamp_us = _parse_optional_timestamp(
                fields[1],
                label=f"{path}:{line_number}",
            )
        elif fields[0] == "last_write_timestamp_us":
            if len(fields) != 2:
                raise GlobalTraceBuildError(
                    f"invalid last timestamp in C++ stats at {path}:{line_number}"
                )
            last_timestamp_us = _parse_optional_timestamp(
                fields[1],
                label=f"{path}:{line_number}",
            )
        elif fields == [
            "volume",
            "compact_volume_id",
            "write_request_count",
            "first_write_timestamp_us",
        ]:
            continue
        elif fields[0] == "volume":
            if len(fields) != 4:
                raise GlobalTraceBuildError(
                    f"invalid volume stats in C++ stats at {path}:{line_number}"
                )
            try:
                compact_id = int(fields[1])
                write_requests = int(fields[2])
            except ValueError as exc:
                raise GlobalTraceBuildError(
                    f"invalid volume stats in C++ stats at {path}:{line_number}"
                ) from exc
            if compact_id not in known_ids:
                raise GlobalTraceBuildError(
                    f"C++ stats contain unknown compact Volume ID {compact_id}"
                )
            if compact_id in seen_ids:
                raise GlobalTraceBuildError(
                    f"C++ stats repeat compact Volume ID {compact_id}"
                )
            if write_requests <= 0:
                raise GlobalTraceBuildError(
                    f"C++ stats contain non-positive count for Volume {compact_id}"
                )
            first_for_volume = _parse_optional_timestamp(
                fields[3],
                label=f"{path}:{line_number}",
            )
            if first_for_volume is None:
                raise GlobalTraceBuildError(
                    f"C++ stats lack first timestamp for Volume {compact_id}"
                )
            stats_by_id[compact_id] = VolumeStats(
                write_requests=write_requests,
                first_write_timestamp_us=first_for_volume,
            )
            seen_ids.add(compact_id)
        else:
            raise GlobalTraceBuildError(
                f"unknown C++ stats row at {path}:{line_number}: {fields[0]!r}"
            )

    if record_count is None:
        raise GlobalTraceBuildError(f"C++ stats lack record_count: {path}")
    if (record_count == 0) != (
        first_timestamp_us is None and last_timestamp_us is None
    ):
        raise GlobalTraceBuildError(f"inconsistent empty-trace stats: {path}")
    if sum(stats.write_requests for stats in stats_by_id.values()) != record_count:
        raise GlobalTraceBuildError(f"C++ stats record count mismatch: {path}")
    return _PublishedRunStats(
        record_count=record_count,
        first_timestamp_us=first_timestamp_us,
        last_timestamp_us=last_timestamp_us,
        stats_by_id=stats_by_id,
    )


def _run_cpp_publisher(
    *,
    cpp_binary: Path,
    run_paths: Sequence[Path],
    trace_staging: Path,
    arrivals_staging: Path,
    time_index_staging: Path,
    stats_staging: Path,
    index_interval_seconds: int,
    progress_every_requests: int,
) -> None:
    if not cpp_binary.is_file():
        raise GlobalTraceBuildError(f"C++ publisher does not exist: {cpp_binary}")
    command = [
        str(cpp_binary),
        "--output-trace",
        str(trace_staging),
        "--arrivals",
        str(arrivals_staging),
        "--time-index",
        str(time_index_staging),
        "--stats",
        str(stats_staging),
        "--index-interval-seconds",
        str(index_interval_seconds),
        "--progress-every-requests",
        str(progress_every_requests),
    ]
    for run_path in run_paths:
        command.extend(("--run", str(run_path)))
    try:
        subprocess.run(command, check=True)
    except OSError as exc:
        raise GlobalTraceBuildError("failed to execute C++ publisher") from exc
    except subprocess.CalledProcessError as exc:
        raise GlobalTraceBuildError(
            f"C++ publisher failed with exit code {exc.returncode}"
        ) from exc


def publish_global_trace_runs(
    *,
    catalog_path: Path | str,
    trace_dir: Path | str,
    runs_dir: Path | str,
    output_path: Path | str,
    cpp_binary: Path | str,
    repair_dir: Path | str | None = None,
    index_interval_seconds: int = 3600,
    progress_every_requests: int = 1_000_000,
    overwrite: bool = False,
) -> GlobalTraceArtifacts:
    """Publish a final global trace from already materialized source runs."""

    if index_interval_seconds <= 0:
        raise GlobalTraceBuildError(
            "index_interval_seconds must be positive"
        )
    if progress_every_requests <= 0:
        raise GlobalTraceBuildError(
            "progress_every_requests must be positive"
        )
    catalog = Path(catalog_path)
    source_dir = Path(trace_dir)
    run_root = Path(runs_dir)
    output = Path(output_path)
    repairs = Path(repair_dir) if repair_dir is not None else None
    publisher = Path(cpp_binary)
    if not catalog.is_file():
        raise GlobalTraceBuildError(f"catalog does not exist: {catalog}")
    if not source_dir.is_dir():
        raise GlobalTraceBuildError(f"trace directory does not exist: {source_dir}")
    if repairs is not None and not repairs.is_dir():
        raise GlobalTraceBuildError(f"repair directory does not exist: {repairs}")
    if repairs is not None:
        _validate_repair_dir_ready(repairs)
    if not run_root.is_dir():
        raise GlobalTraceBuildError(f"runs directory does not exist: {run_root}")

    catalog_entries = load_catalog_entries(catalog, source_dir)
    build_entries = apply_trace_repairs(catalog_entries, repairs)
    selection = select_catalog_volumes(build_entries, require_all=False)
    artifacts = artifact_paths(output)
    _validate_output_separation(
        artifacts=artifacts,
        catalog_path=catalog,
        trace_dirs=(
            (source_dir, repairs)
            if repairs is not None
            else (source_dir,)
        ),
        catalog_entries=build_entries,
    )
    _ensure_artifacts_available(artifacts, overwrite=overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)

    run_paths = _select_latest_run_stage(run_root)
    trace_staging = _staging_path(artifacts.trace_path)
    arrivals_staging = _staging_path(artifacts.arrivals_path)
    time_index_staging = _staging_path(artifacts.time_index_path)
    manifest_staging = _staging_path(artifacts.manifest_path)
    stats_staging = output.parent / f".{output.name}.cpp-publish-stats.tsv"
    staging_paths = (
        trace_staging,
        arrivals_staging,
        time_index_staging,
        manifest_staging,
        stats_staging,
    )
    for path in staging_paths:
        path.unlink(missing_ok=True)

    try:
        _run_cpp_publisher(
            cpp_binary=publisher,
            run_paths=run_paths,
            trace_staging=trace_staging,
            arrivals_staging=arrivals_staging,
            time_index_staging=time_index_staging,
            stats_staging=stats_staging,
            index_interval_seconds=index_interval_seconds,
            progress_every_requests=progress_every_requests,
        )
        published = _read_cpp_publish_stats(stats_staging, selection.volumes)
        manifest = _build_manifest(
            artifacts=artifacts,
            volumes=selection.volumes,
            stats_by_id=published.stats_by_id,
            catalog_volume_count=selection.catalog_volume_count,
            missing_volume_ids=selection.missing_volume_ids,
            record_count=published.record_count,
            first_timestamp_us=published.first_timestamp_us,
            last_timestamp_us=published.last_timestamp_us,
            index_interval_seconds=index_interval_seconds,
            publish_mode="cpp_staged_replace",
            source_merge_mode="cpp_source_runs",
        )
        manifest_staging.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        artifacts.manifest_path.unlink(missing_ok=True)
        trace_staging.replace(artifacts.trace_path)
        arrivals_staging.replace(artifacts.arrivals_path)
        time_index_staging.replace(artifacts.time_index_path)
        manifest_staging.replace(artifacts.manifest_path)
        stats_staging.unlink(missing_ok=True)
    except BaseException:
        for path in staging_paths:
            path.unlink(missing_ok=True)
        raise
    return artifacts


def build_global_trace(
    *,
    catalog_path: Path | str,
    trace_dir: Path | str,
    output_path: Path | str,
    repair_dir: Path | str | None = None,
    fan_in: int = 128,
    source_workers: int = 1,
    index_interval_seconds: int = 3600,
    progress_every_requests: int = 1_000_000,
    progress: ProgressCallback | None = None,
    overwrite: bool = False,
    low_space: bool = False,
) -> GlobalTraceArtifacts:
    """Merge available catalog Volumes into one chronological write stream."""

    if fan_in < 2:
        raise GlobalTraceBuildError("fan_in must be at least 2")
    if source_workers <= 0:
        raise GlobalTraceBuildError("source_workers must be positive")
    if index_interval_seconds <= 0:
        raise GlobalTraceBuildError(
            "index_interval_seconds must be positive"
        )
    if progress_every_requests <= 0:
        raise GlobalTraceBuildError(
            "progress_every_requests must be positive"
        )
    catalog = Path(catalog_path)
    source_dir = Path(trace_dir)
    repairs = Path(repair_dir) if repair_dir is not None else None
    output = Path(output_path)
    if not catalog.is_file():
        raise GlobalTraceBuildError(f"catalog does not exist: {catalog}")
    if not source_dir.is_dir():
        raise GlobalTraceBuildError(f"trace directory does not exist: {source_dir}")
    if repairs is not None and not repairs.is_dir():
        raise GlobalTraceBuildError(f"repair directory does not exist: {repairs}")
    if repairs is not None:
        _validate_repair_dir_ready(repairs)

    catalog_entries = load_catalog_entries(catalog, source_dir)
    build_entries = apply_trace_repairs(catalog_entries, repairs)
    selection = select_catalog_volumes(build_entries, require_all=False)
    artifacts = artifact_paths(output)
    _validate_output_separation(
        artifacts=artifacts,
        catalog_path=catalog,
        trace_dirs=(
            (source_dir, repairs)
            if repairs is not None
            else (source_dir,)
        ),
        catalog_entries=build_entries,
    )
    _ensure_artifacts_available(artifacts, overwrite=overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)

    if progress is not None and selection.missing_volume_ids:
        progress({
            "phase": "catalog",
            "missing_volumes": list(selection.missing_volume_ids),
            "skipped_missing_count": len(selection.missing_volume_ids),
        })

    if low_space:
        _validate_low_space_fd_limit(len(selection.volumes))
        stats_by_id = {
            volume.compact_volume_id: VolumeStats()
            for volume in selection.volumes
        }
        records = _encoded_global_records(merge_iterators([
            iter_volume_writes(volume, stats_by_id[volume.compact_volume_id])
            for volume in selection.volumes
        ]))
        _write_final_artifacts(
            records=records,
            artifacts=artifacts,
            volumes=selection.volumes,
            stats_by_id=stats_by_id,
            catalog_volume_count=selection.catalog_volume_count,
            missing_volume_ids=selection.missing_volume_ids,
            index_interval_seconds=index_interval_seconds,
            progress=progress,
            progress_every_requests=progress_every_requests,
            direct_output=True,
            source_merge_mode="stream_sources",
        )
        return artifacts

    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.merge-",
        dir=output.parent,
    ) as temp_dir:
        work_dir = Path(temp_dir)
        source_runs = _build_source_runs(
            volumes=selection.volumes,
            fan_in=fan_in,
            source_workers=source_workers,
            work_dir=work_dir,
            progress=progress,
            progress_every_requests=progress_every_requests,
        )
        records: Iterable[tuple[int, int, bytes]]
        source_merge_mode: str
        if source_runs.run_paths:
            if len(source_runs.run_paths) <= fan_in:
                records = merge_run_record_lines(source_runs.run_paths)
                source_merge_mode = "source_runs_fast"
            else:
                records = _encoded_global_records(
                    _merge_all_runs(
                        source_runs.run_paths,
                        fan_in=fan_in,
                        work_dir=work_dir,
                        progress=progress,
                        progress_every_requests=progress_every_requests,
                    )
                )
                source_merge_mode = "source_runs"
        else:
            records = iter(())
            source_merge_mode = "source_runs_fast"
        _write_final_artifacts(
            records=records,
            artifacts=artifacts,
            volumes=selection.volumes,
            stats_by_id=source_runs.stats_by_id,
            catalog_volume_count=selection.catalog_volume_count,
            missing_volume_ids=selection.missing_volume_ids,
            index_interval_seconds=index_interval_seconds,
            progress=progress,
            progress_every_requests=progress_every_requests,
            direct_output=False,
            source_merge_mode=source_merge_mode,
        )
    return artifacts
