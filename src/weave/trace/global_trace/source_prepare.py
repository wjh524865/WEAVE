"""Prepare per-Volume trace CSVs before global-trace construction."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import ExitStack
import csv
import heapq
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

from weave.trace.volume_csv import CatalogVolume, load_catalog_entries, parse_timestamp_us, required_trace_columns
from weave.trace.global_trace.format import GlobalTraceBuildError


PrepareProgressCallback = Callable[[dict[str, object]], None]
SOURCE_PREP_MANIFEST_SCHEMA = "wasp-global-trace-source-prep-v1"


@dataclass(frozen=True)
class VolumeOrderScan:
    compact_volume_id: int
    volume_id: str
    trace_path: Path
    status: str
    write_requests: int
    previous_line_number: int | None = None
    previous_timestamp_us: int | None = None
    current_line_number: int | None = None
    current_timestamp_us: int | None = None


@dataclass(frozen=True)
class SourcePrepareResult:
    output_dir: Path
    report_path: Path
    catalog_volume_count: int
    clean_count: int
    repaired_count: int
    missing_count: int
    unsorted_volumes: tuple[VolumeOrderScan, ...]
    missing_volume_ids: tuple[str, ...]
    repair_complete: bool = False


def _path_contains(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_prepare_paths(
    *,
    catalog_path: Path,
    trace_dir: Path,
    output_dir: Path,
) -> None:
    output = output_dir.resolve()
    source = trace_dir.resolve()
    catalog = catalog_path.resolve()
    if (
        output == source
        or _path_contains(source, output)
        or _path_contains(output, source)
        or _path_contains(output, catalog)
    ):
        raise GlobalTraceBuildError(
            "repair overlay directory must be separate from source data"
        )


def scan_volume_order(volume: CatalogVolume) -> VolumeOrderScan:
    """Scan one Volume and report whether write timestamps are nondecreasing."""

    if not volume.trace_path.is_file():
        return VolumeOrderScan(
            compact_volume_id=volume.compact_volume_id,
            volume_id=volume.volume_id,
            trace_path=volume.trace_path,
            status="missing",
            write_requests=0,
        )

    try:
        handle = volume.trace_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        )
    except OSError as exc:
        raise GlobalTraceBuildError(
            f"cannot open trace {volume.trace_path}"
        ) from exc

    previous_timestamp_us: int | None = None
    previous_line_number: int | None = None
    first_previous_timestamp_us: int | None = None
    first_previous_line_number: int | None = None
    first_current_timestamp_us: int | None = None
    first_current_line_number: int | None = None
    write_requests = 0

    with handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise GlobalTraceBuildError(
                f"trace has no header: {volume.trace_path}"
            ) from exc
        column = required_trace_columns(header, volume.trace_path)
        primitive_index = column["primitive"]
        timestamp_index = column["timestamp"]
        disk_index = column["disk"]
        required_width = max(column.values()) + 1

        for row_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) < required_width:
                raise GlobalTraceBuildError(
                    f"trace row has too few fields at "
                    f"{volume.trace_path}:{row_number}"
                )
            if row[primitive_index].strip().lower() != "1/write":
                continue
            disk_id = row[disk_index].strip()
            if disk_id != volume.volume_id:
                raise GlobalTraceBuildError(
                    f"disk field {disk_id!r} does not match catalog volume "
                    f"{volume.volume_id!r} at {volume.trace_path}:{row_number}"
                )
            timestamp_us = parse_timestamp_us(
                row[timestamp_index],
                label=f"{volume.trace_path}:{row_number}",
            )
            if (
                previous_timestamp_us is not None
                and timestamp_us < previous_timestamp_us
                and first_current_timestamp_us is None
            ):
                first_previous_timestamp_us = previous_timestamp_us
                first_previous_line_number = previous_line_number
                first_current_timestamp_us = timestamp_us
                first_current_line_number = row_number
            previous_timestamp_us = timestamp_us
            previous_line_number = row_number
            write_requests += 1

    status = "unsorted" if first_current_timestamp_us is not None else "ok"
    return VolumeOrderScan(
        compact_volume_id=volume.compact_volume_id,
        volume_id=volume.volume_id,
        trace_path=volume.trace_path,
        status=status,
        write_requests=write_requests,
        previous_line_number=first_previous_line_number,
        previous_timestamp_us=first_previous_timestamp_us,
        current_line_number=first_current_line_number,
        current_timestamp_us=first_current_timestamp_us,
    )


def _scan_all_volumes(
    volumes: Sequence[CatalogVolume],
    *,
    workers: int,
    progress: PrepareProgressCallback | None,
) -> list[VolumeOrderScan]:
    results: dict[int, VolumeOrderScan] = {}
    completed = 0
    total = len(volumes)

    def publish(result: VolumeOrderScan) -> None:
        nonlocal completed
        completed += 1
        results[result.compact_volume_id] = result
        if progress is not None:
            progress({
                "phase": "scan",
                "complete": True,
                "scanned_volumes": completed,
                "total_volumes": total,
                "compact_volume_id": result.compact_volume_id,
                "volume_id": result.volume_id,
                "status": result.status,
                "write_requests": result.write_requests,
            })

    if workers == 1 or len(volumes) <= 1:
        for volume in volumes:
            publish(scan_volume_order(volume))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(volumes))) as executor:
            future_to_volume = {
                executor.submit(scan_volume_order, volume): volume
                for volume in volumes
            }
            for future in as_completed(future_to_volume):
                publish(future.result())

    return [results[volume.compact_volume_id] for volume in volumes]


def _remove_existing_output(path: Path, *, overwrite: bool) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if not overwrite:
        raise GlobalTraceBuildError(
            f"repair overlay already exists; pass overwrite=True: {path}"
        )
    if path.is_dir() and not path.is_symlink():
        raise GlobalTraceBuildError(
            f"repair overlay path is a directory, not a file: {path}"
        )
    path.unlink()


def _repair_progress_path(output_dir: Path, volume_id: str) -> Path:
    return output_dir / f".{volume_id}.repair.progress.json"


def _discard_repair_intermediates(output_dir: Path, volume_id: str) -> None:
    target = output_dir / f"{volume_id}.csv"
    target.with_name(f".{target.name}.writing").unlink(missing_ok=True)
    progress_path = _repair_progress_path(output_dir, volume_id)
    progress_path.unlink(missing_ok=True)
    progress_path.with_suffix(progress_path.suffix + ".writing").unlink(
        missing_ok=True
    )
    prefixes = (
        f".{volume_id}.repair-",
        f".{volume_id}.sort-",
    )
    for path in output_dir.iterdir():
        if (
            path.is_dir()
            and not path.is_symlink()
            and path.name.startswith(prefixes)
        ):
            shutil.rmtree(path)


def _write_repair_progress(
    path: Path | None,
    payload: dict[str, object],
) -> None:
    if path is None:
        return
    staging = path.with_suffix(path.suffix + ".writing")
    staging.write_text(
        json.dumps(payload, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    staging.replace(path)


def _read_repair_progress(path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _iter_write_rows(
    volume: CatalogVolume,
) -> tuple[list[str], Iterator[tuple[int, int, list[str]]]]:
    try:
        handle = volume.trace_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        )
    except OSError as exc:
        raise GlobalTraceBuildError(
            f"cannot open trace {volume.trace_path}"
        ) from exc
    reader = csv.reader(handle)
    try:
        header = next(reader)
    except StopIteration as exc:
        handle.close()
        raise GlobalTraceBuildError(
            f"trace has no header: {volume.trace_path}"
        ) from exc
    column = required_trace_columns(header, volume.trace_path)
    primitive_index = column["primitive"]
    timestamp_index = column["timestamp"]
    required_width = max(column.values()) + 1

    def iterator() -> Iterator[tuple[int, int, list[str]]]:
        with handle:
            for row_number, row in enumerate(reader, start=2):
                if not row:
                    continue
                if len(row) < required_width:
                    raise GlobalTraceBuildError(
                        f"trace row has too few fields at "
                        f"{volume.trace_path}:{row_number}"
                    )
                if row[primitive_index].strip().lower() != "1/write":
                    continue
                timestamp_us = parse_timestamp_us(
                    row[timestamp_index],
                    label=f"{volume.trace_path}:{row_number}",
                )
                yield timestamp_us, row_number, row

    return header, iterator()


def _read_repair_run_row(
    reader: csv.reader,
) -> tuple[int, int, list[str]] | None:
    try:
        row = next(reader)
    except StopIteration:
        return None
    if len(row) < 2:
        raise GlobalTraceBuildError("invalid repair run")
    return int(row[0]), int(row[1]), row[2:]


def _merge_repair_runs(
    runs: Sequence[Path],
    output_path: Path,
    *,
    header: Sequence[str] | None,
) -> None:
    with ExitStack() as stack:
        writer_handle = stack.enter_context(
            output_path.open("w", encoding="utf-8", newline="")
        )
        writer = csv.writer(writer_handle)
        if header is not None:
            writer.writerow(header)
        heap: list[tuple[int, int, int, list[str], csv.reader]] = []
        for run_index, run in enumerate(runs):
            handle = stack.enter_context(
                run.open("r", encoding="utf-8", newline="")
            )
            reader = csv.reader(handle)
            parsed = _read_repair_run_row(reader)
            if parsed is None:
                continue
            timestamp_us, row_number, row = parsed
            heapq.heappush(heap, (
                timestamp_us,
                row_number,
                run_index,
                row,
                reader,
            ))
        while heap:
            timestamp_us, row_number, run_index, row, reader = heapq.heappop(
                heap
            )
            if header is None:
                writer.writerow([timestamp_us, row_number, *row])
            else:
                writer.writerow(row)
            parsed = _read_repair_run_row(reader)
            if parsed is None:
                continue
            next_timestamp_us, next_row_number, next_row = parsed
            heapq.heappush(heap, (
                next_timestamp_us,
                next_row_number,
                run_index,
                next_row,
                reader,
            ))


def repair_volume_order(
    volume: CatalogVolume,
    target_path: Path,
    *,
    overwrite: bool,
    repair_merge_fan_in: int,
    progress_path: Path | None = None,
) -> None:
    """Write a repaired, write-only CSV for one unsorted Volume."""

    if repair_merge_fan_in < 2:
        raise GlobalTraceBuildError("repair_merge_fan_in must be at least 2")
    _remove_existing_output(target_path, overwrite=overwrite)
    staging_path = target_path.with_name(f".{target_path.name}.writing")
    staging_path.unlink(missing_ok=True)
    _write_repair_progress(
        progress_path,
        {
            "phase": "repair",
            "stage": "read",
            "volume_id": volume.volume_id,
            "compact_volume_id": volume.compact_volume_id,
            "write_requests": 0,
            "runs": 0,
        },
    )

    with tempfile.TemporaryDirectory(
        prefix=f".{volume.volume_id}.repair-",
        dir=target_path.parent,
    ) as temp_dir:
        repair_dir = Path(temp_dir)
        header, rows = _iter_write_rows(volume)
        runs: list[Path] = []
        write_requests = 0
        previous_timestamp_us: int | None = None
        run_handle = None
        run_writer = None

        try:
            for timestamp_us, row_number, row in rows:
                if (
                    run_writer is None
                    or (
                        previous_timestamp_us is not None
                        and timestamp_us < previous_timestamp_us
                    )
                ):
                    if run_handle is not None:
                        run_handle.close()
                    run_path = repair_dir / f"run-{len(runs):06d}.csv"
                    run_handle = run_path.open(
                        "w",
                        encoding="utf-8",
                        newline="",
                    )
                    run_writer = csv.writer(run_handle)
                    runs.append(run_path)
                    _write_repair_progress(
                        progress_path,
                        {
                            "phase": "repair",
                            "stage": "read",
                            "volume_id": volume.volume_id,
                            "compact_volume_id": volume.compact_volume_id,
                            "write_requests": write_requests,
                            "runs": len(runs),
                        },
                    )

                run_writer.writerow([timestamp_us, row_number, *row])
                previous_timestamp_us = timestamp_us
                write_requests += 1
                if write_requests % 1_000_000 == 0:
                    _write_repair_progress(
                        progress_path,
                        {
                            "phase": "repair",
                            "stage": "read",
                            "volume_id": volume.volume_id,
                            "compact_volume_id": volume.compact_volume_id,
                            "write_requests": write_requests,
                            "runs": len(runs),
                        },
                    )
        finally:
            if run_handle is not None:
                run_handle.close()

        generation = 0
        while len(runs) > repair_merge_fan_in:
            _write_repair_progress(
                progress_path,
                {
                    "phase": "repair",
                    "stage": "merge",
                    "volume_id": volume.volume_id,
                    "compact_volume_id": volume.compact_volume_id,
                    "write_requests": write_requests,
                    "runs": len(runs),
                    "merge_generation": generation,
                },
            )
            next_runs: list[Path] = []
            for group_index, start in enumerate(
                range(0, len(runs), repair_merge_fan_in)
            ):
                group = runs[start:start + repair_merge_fan_in]
                merged = repair_dir / (
                    f"merge-{generation:03d}-{group_index:06d}.csv"
                )
                _merge_repair_runs(group, merged, header=None)
                next_runs.append(merged)
                for run in group:
                    run.unlink()
            runs = next_runs
            generation += 1

        _write_repair_progress(
            progress_path,
            {
                "phase": "repair",
                "stage": "publish",
                "volume_id": volume.volume_id,
                "compact_volume_id": volume.compact_volume_id,
                "write_requests": write_requests,
                "runs": len(runs),
                "merge_generation": generation,
            },
        )
        if runs:
            _merge_repair_runs(runs, staging_path, header=header)
        else:
            with staging_path.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow(header)
        staging_path.replace(target_path)
    _write_repair_progress(
        progress_path,
        {
            "phase": "repair",
            "stage": "complete",
            "complete": True,
            "volume_id": volume.volume_id,
            "compact_volume_id": volume.compact_volume_id,
            "write_requests": write_requests,
        },
    )


def _repair_one_volume(
    *,
    volume: CatalogVolume,
    target: Path,
    overwrite: bool,
    repair_merge_fan_in: int,
    progress_path: Path,
) -> str:
    repair_volume_order(
        volume,
        target,
        overwrite=overwrite,
        repair_merge_fan_in=repair_merge_fan_in,
        progress_path=progress_path,
    )
    return volume.volume_id


def _publish_repair_progress(
    event: dict[str, object],
    progress: PrepareProgressCallback | None,
) -> None:
    if progress is not None:
        progress(event)


def _repair_unsorted_volumes(
    *,
    volumes: Sequence[CatalogVolume],
    scan_by_id: dict[int, VolumeOrderScan],
    output_dir: Path,
    repair_workers: int,
    overwrite: bool,
    force_repair: bool,
    repair_merge_fan_in: int,
    progress: PrepareProgressCallback | None,
) -> None:
    unsorted_volumes = [
        volume
        for volume in volumes
        if scan_by_id[volume.compact_volume_id].status == "unsorted"
    ]
    total = len(unsorted_volumes)
    completed = 0
    tasks: list[CatalogVolume] = []
    for volume in volumes:
        result = scan_by_id[volume.compact_volume_id]
        target = output_dir / f"{volume.volume_id}.csv"
        if result.status != "unsorted":
            _discard_repair_intermediates(output_dir, volume.volume_id)
            _remove_existing_output(target, overwrite=overwrite)
        elif target.is_file() and not force_repair:
            _discard_repair_intermediates(output_dir, volume.volume_id)
            completed += 1
            _publish_repair_progress(
                {
                    "phase": "repair",
                    "complete": True,
                    "reused": True,
                    "volume_id": volume.volume_id,
                    "compact_volume_id": volume.compact_volume_id,
                    "repaired_volumes": completed,
                    "total_repair_volumes": total,
                },
                progress,
            )
        else:
            tasks.append(volume)
    if not tasks:
        return

    if repair_workers == 1 or len(tasks) == 1:
        repaired_count = completed
        for volume in tasks:
            target = output_dir / f"{volume.volume_id}.csv"
            progress_path = _repair_progress_path(output_dir, volume.volume_id)
            _discard_repair_intermediates(output_dir, volume.volume_id)
            _publish_repair_progress(
                {
                    "phase": "repair",
                    "volume_id": volume.volume_id,
                    "compact_volume_id": volume.compact_volume_id,
                    "repaired_volumes": repaired_count,
                    "total_repair_volumes": total,
                },
                progress,
            )
            repair_volume_order(
                volume,
                target,
                overwrite=overwrite or force_repair,
                repair_merge_fan_in=repair_merge_fan_in,
                progress_path=progress_path,
            )
            repaired_count += 1
            latest = _read_repair_progress(progress_path) or {}
            latest.update({
                "phase": "repair",
                "complete": True,
                "volume_id": volume.volume_id,
                "compact_volume_id": volume.compact_volume_id,
                "repaired_volumes": repaired_count,
                "total_repair_volumes": total,
            })
            _publish_repair_progress(latest, progress)
            progress_path.unlink(missing_ok=True)
        return

    with ProcessPoolExecutor(max_workers=min(repair_workers, len(tasks))) as executor:
        future_to_volume = {}
        last_progress: dict[int, str] = {}
        for volume in tasks:
            progress_path = _repair_progress_path(output_dir, volume.volume_id)
            _discard_repair_intermediates(output_dir, volume.volume_id)
            future = executor.submit(
                _repair_one_volume,
                volume=volume,
                target=output_dir / f"{volume.volume_id}.csv",
                overwrite=overwrite or force_repair,
                repair_merge_fan_in=repair_merge_fan_in,
                progress_path=progress_path,
            )
            future_to_volume[future] = volume
            _publish_repair_progress(
                {
                    "phase": "repair",
                    "volume_id": volume.volume_id,
                    "compact_volume_id": volume.compact_volume_id,
                    "repaired_volumes": completed,
                    "total_repair_volumes": total,
                },
                progress,
            )

        pending = set(future_to_volume)
        repaired_count = completed
        while pending:
            done, pending = wait(
                pending,
                timeout=1.0,
                return_when=FIRST_COMPLETED,
            )
            for volume in tasks:
                progress_path = _repair_progress_path(output_dir, volume.volume_id)
                event = _read_repair_progress(progress_path)
                if event is None:
                    continue
                key = json.dumps(event, sort_keys=True)
                if last_progress.get(volume.compact_volume_id) != key:
                    event["repaired_volumes"] = repaired_count
                    event["total_repair_volumes"] = total
                    _publish_repair_progress(event, progress)
                    last_progress[volume.compact_volume_id] = key

            for future in sorted(done, key=lambda item: future_to_volume[item].compact_volume_id):
                volume = future_to_volume[future]
                future.result()
                repaired_count += 1
                progress_path = _repair_progress_path(output_dir, volume.volume_id)
                event = _read_repair_progress(progress_path) or {
                    "phase": "repair",
                    "volume_id": volume.volume_id,
                    "compact_volume_id": volume.compact_volume_id,
                }
                event.update({
                    "complete": True,
                    "repaired_volumes": repaired_count,
                    "total_repair_volumes": total,
                })
                _publish_repair_progress(event, progress)
                progress_path.unlink(missing_ok=True)


def _scan_to_dict(result: VolumeOrderScan) -> dict[str, object]:
    payload: dict[str, object] = {
        "compact_volume_id": result.compact_volume_id,
        "volume_id": result.volume_id,
        "trace_path": str(result.trace_path),
        "status": result.status,
        "write_requests": result.write_requests,
    }
    if result.status == "unsorted":
        payload.update({
            "previous_line_number": result.previous_line_number,
            "previous_timestamp_us": result.previous_timestamp_us,
            "current_line_number": result.current_line_number,
            "current_timestamp_us": result.current_timestamp_us,
        })
    return payload


def _result_from_scans(
    *,
    output_dir: Path,
    report_path: Path,
    scans: Sequence[VolumeOrderScan],
    repaired_count: int,
    repair_complete: bool,
) -> SourcePrepareResult:
    unsorted = tuple(result for result in scans if result.status == "unsorted")
    missing = tuple(result for result in scans if result.status == "missing")
    return SourcePrepareResult(
        output_dir=output_dir,
        report_path=report_path,
        catalog_volume_count=len(scans),
        clean_count=sum(1 for result in scans if result.status == "ok"),
        repaired_count=repaired_count,
        missing_count=len(missing),
        unsorted_volumes=unsorted,
        missing_volume_ids=tuple(result.volume_id for result in missing),
        repair_complete=repair_complete,
    )


def _write_source_prepare_manifest(
    *,
    report_path: Path,
    scans: Sequence[VolumeOrderScan],
    repaired_count: int,
    repair_complete: bool,
) -> None:
    manifest = {
        "schema_version": SOURCE_PREP_MANIFEST_SCHEMA,
        "catalog_volume_count": len(scans),
        "clean_count": sum(1 for result in scans if result.status == "ok"),
        "unsorted_count": sum(1 for result in scans if result.status == "unsorted"),
        "repaired_count": repaired_count,
        "repair_complete": repair_complete,
        "missing_count": sum(1 for result in scans if result.status == "missing"),
        "overlay_semantics": "only repaired unsorted Volumes are stored",
        "request_filter": "primitive == 1/write for repaired overlay files",
        "volumes": [_scan_to_dict(result) for result in scans],
    }
    report_staging = report_path.with_name(f".{report_path.name}.writing")
    report_staging.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    report_staging.replace(report_path)


def _load_source_prepare_scans(
    *,
    report_path: Path,
    volumes: Sequence[CatalogVolume],
) -> list[VolumeOrderScan]:
    if not report_path.is_file():
        raise GlobalTraceBuildError(
            f"source preparation report does not exist; run scan first: "
            f"{report_path}"
        )
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GlobalTraceBuildError(
            f"invalid source preparation report: {report_path}"
        ) from exc
    if not isinstance(payload, dict):
        raise GlobalTraceBuildError(
            f"invalid source preparation report: {report_path}"
        )
    if payload.get("schema_version") != SOURCE_PREP_MANIFEST_SCHEMA:
        raise GlobalTraceBuildError(
            f"unsupported source preparation report schema: {report_path}"
        )
    volume_payloads = payload.get("volumes")
    if not isinstance(volume_payloads, list) or len(volume_payloads) != len(volumes):
        raise GlobalTraceBuildError(
            f"source preparation report does not match catalog: {report_path}"
        )

    scans: list[VolumeOrderScan] = []
    for expected, item in zip(volumes, volume_payloads):
        if not isinstance(item, dict):
            raise GlobalTraceBuildError(
                f"invalid source preparation report volume entry: {report_path}"
            )
        status = item.get("status")
        if status not in {"ok", "unsorted", "missing"}:
            raise GlobalTraceBuildError(
                f"invalid source preparation report status: {report_path}"
            )
        compact_volume_id = item.get("compact_volume_id")
        volume_id = item.get("volume_id")
        if (
            compact_volume_id != expected.compact_volume_id
            or volume_id != expected.volume_id
        ):
            raise GlobalTraceBuildError(
                f"source preparation report does not match catalog: "
                f"{report_path}"
            )
        scans.append(VolumeOrderScan(
            compact_volume_id=expected.compact_volume_id,
            volume_id=expected.volume_id,
            trace_path=expected.trace_path,
            status=status,
            write_requests=int(item.get("write_requests", 0)),
            previous_line_number=item.get("previous_line_number"),
            previous_timestamp_us=item.get("previous_timestamp_us"),
            current_line_number=item.get("current_line_number"),
            current_timestamp_us=item.get("current_timestamp_us"),
        ))
    return scans


def scan_global_trace_sources(
    *,
    catalog_path: Path | str,
    trace_dir: Path | str,
    output_dir: Path | str,
    report_path: Path | str | None = None,
    workers: int = 1,
    progress: PrepareProgressCallback | None = None,
) -> SourcePrepareResult:
    """Scan all catalog Volumes and persist the source-preparation report."""

    if workers <= 0:
        raise GlobalTraceBuildError("workers must be positive")
    catalog = Path(catalog_path)
    source_dir = Path(trace_dir)
    prepared_dir = Path(output_dir)
    report = (
        Path(report_path)
        if report_path is not None
        else prepared_dir / "source-prep.manifest.json"
    )
    if not catalog.is_file():
        raise GlobalTraceBuildError(f"catalog does not exist: {catalog}")
    if not source_dir.is_dir():
        raise GlobalTraceBuildError(f"trace directory does not exist: {source_dir}")
    _validate_prepare_paths(
        catalog_path=catalog,
        trace_dir=source_dir,
        output_dir=prepared_dir,
    )

    volumes = load_catalog_entries(catalog, source_dir)
    scans = _scan_all_volumes(volumes, workers=workers, progress=progress)
    unsorted = tuple(result for result in scans if result.status == "unsorted")
    missing = tuple(result for result in scans if result.status == "missing")
    if progress is not None:
        progress({
            "phase": "scan-summary",
            "catalog_volume_count": len(scans),
            "clean_count": sum(1 for result in scans if result.status == "ok"),
            "unsorted_count": len(unsorted),
            "missing_count": len(missing),
            "unsorted_volumes": [result.volume_id for result in unsorted],
            "missing_volumes": [result.volume_id for result in missing],
        })

    prepared_dir.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    _write_source_prepare_manifest(
        report_path=report,
        scans=scans,
        repaired_count=0,
        repair_complete=False,
    )
    return _result_from_scans(
        output_dir=prepared_dir,
        report_path=report,
        scans=scans,
        repaired_count=0,
        repair_complete=False,
    )


def repair_global_trace_sources(
    *,
    catalog_path: Path | str,
    trace_dir: Path | str,
    output_dir: Path | str,
    report_path: Path | str | None = None,
    repair_workers: int = 1,
    overwrite: bool = False,
    force_repair: bool = False,
    repair_merge_fan_in: int = 128,
    progress: PrepareProgressCallback | None = None,
) -> SourcePrepareResult:
    """Repair Volumes listed as unsorted in a persisted scan report."""

    if repair_workers <= 0:
        raise GlobalTraceBuildError("repair_workers must be positive")
    catalog = Path(catalog_path)
    source_dir = Path(trace_dir)
    prepared_dir = Path(output_dir)
    report = (
        Path(report_path)
        if report_path is not None
        else prepared_dir / "source-prep.manifest.json"
    )
    if not catalog.is_file():
        raise GlobalTraceBuildError(f"catalog does not exist: {catalog}")
    if not source_dir.is_dir():
        raise GlobalTraceBuildError(f"trace directory does not exist: {source_dir}")
    _validate_prepare_paths(
        catalog_path=catalog,
        trace_dir=source_dir,
        output_dir=prepared_dir,
    )

    volumes = load_catalog_entries(catalog, source_dir)
    scans = _load_source_prepare_scans(report_path=report, volumes=volumes)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    scan_by_id = {result.compact_volume_id: result for result in scans}
    _repair_unsorted_volumes(
        volumes=volumes,
        scan_by_id=scan_by_id,
        output_dir=prepared_dir,
        repair_workers=repair_workers,
        overwrite=overwrite,
        force_repair=force_repair,
        repair_merge_fan_in=repair_merge_fan_in,
        progress=progress,
    )
    repaired_count = sum(1 for result in scans if result.status == "unsorted")
    _write_source_prepare_manifest(
        report_path=report,
        scans=scans,
        repaired_count=repaired_count,
        repair_complete=True,
    )
    return _result_from_scans(
        output_dir=prepared_dir,
        report_path=report,
        scans=scans,
        repaired_count=repaired_count,
        repair_complete=True,
    )


def prepare_global_trace_sources(
    *,
    catalog_path: Path | str,
    trace_dir: Path | str,
    output_dir: Path | str,
    report_path: Path | str | None = None,
    workers: int = 1,
    repair_workers: int = 1,
    overwrite: bool = False,
    force_repair: bool = False,
    repair_merge_fan_in: int = 128,
    progress: PrepareProgressCallback | None = None,
) -> SourcePrepareResult:
    """Scan all catalog Volumes, then repair the persisted unsorted list."""

    scan_global_trace_sources(
        catalog_path=catalog_path,
        trace_dir=trace_dir,
        output_dir=output_dir,
        report_path=report_path,
        workers=workers,
        progress=progress,
    )
    return repair_global_trace_sources(
        catalog_path=catalog_path,
        trace_dir=trace_dir,
        output_dir=output_dir,
        report_path=report_path,
        repair_workers=repair_workers,
        overwrite=overwrite,
        force_repair=force_repair,
        repair_merge_fan_in=repair_merge_fan_in,
        progress=progress,
    )


__all__ = [
    "SOURCE_PREP_MANIFEST_SCHEMA",
    "SourcePrepareResult",
    "VolumeOrderScan",
    "prepare_global_trace_sources",
    "repair_global_trace_sources",
    "scan_global_trace_sources",
    "repair_volume_order",
    "scan_volume_order",
]
