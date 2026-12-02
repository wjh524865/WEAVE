"""Build a canonical trace whose post-prefix writes stay in a frozen WSS."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Mapping, Sequence

from weave.trace.global_trace.frozen_selection import write_frozen_segment_selection
from weave.trace.global_trace.frozen_native import DEFAULT_NATIVE_BINARY, require_segment_selection, resolve_frozen_wss_binary

from weave.trace.global_trace.format import GlobalTraceArtifacts, GlobalTraceBuildError, artifact_paths, format_timestamp_us, load_global_trace_manifest


FROZEN_WSS_DERIVATION_SCHEMA = "wasp-frozen-wss-trace-derivation-v1"
FROZEN_WSS_REFERENCE_SCHEMA = "wasp-frozen-wss-reference-v1"
FROZEN_WSS_NATIVE_STATS_SCHEMA = "wasp-frozen-wss-trace-native-stats-v1"
FROZEN_WSS_CATALOG_SCHEMA = "wasp-frozen-wss-catalog-v1"
BLOCKS_PER_GIB = (1024**3) // 4096


@dataclass(frozen=True)
class FrozenWssTraceArtifacts:
    """Published canonical trace plus its frozen-WSS provenance artifacts."""

    trace: GlobalTraceArtifacts
    reference_wss_path: Path
    native_stats_path: Path


@dataclass(frozen=True)
class _NativeStats:
    metrics: dict[str, int]
    volumes: dict[int, tuple[int, int | None]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _staging(path: Path) -> Path:
    return path.with_name(f".{path.name}.writing")


def _reference_path(output: Path) -> Path:
    return Path(f"{output}.reference-wss.json")


def _native_stats_path(output: Path) -> Path:
    return Path(f"{output}.frozen-wss-stats.tsv")


def _write_catalog(path: Path, manifest_payload: Mapping[str, object]) -> int:
    volumes = manifest_payload.get("volumes")
    if not isinstance(volumes, list) or not volumes:
        raise GlobalTraceBuildError("source global trace manifest has no Volumes")
    ordered = sorted(volumes, key=lambda item: item["compact_volume_id"])
    base_page = 0
    with path.open("w", encoding="ascii", newline="") as stream:
        stream.write(f"# {FROZEN_WSS_CATALOG_SCHEMA}\n")
        stream.write("compact_volume_id\ttotal_pages\tbase_page\n")
        for item in ordered:
            compact_id = item.get("compact_volume_id")
            disk_size_gb = item.get("disk_size_gb")
            if (
                type(compact_id) is not int
                or compact_id < 0
                or type(disk_size_gb) is not int
                or disk_size_gb <= 0
            ):
                raise GlobalTraceBuildError("source manifest has an invalid Volume")
            total_pages = disk_size_gb * BLOCKS_PER_GIB
            stream.write(f"{compact_id}\t{total_pages}\t{base_page}\n")
            base_page += total_pages
    return base_page


def _read_native_stats(path: Path) -> _NativeStats:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except OSError as exc:
        raise GlobalTraceBuildError(f"cannot read frozen-WSS native stats: {path}") from exc
    if (
        len(lines) < 3
        or lines[0] != f"# {FROZEN_WSS_NATIVE_STATS_SCHEMA}"
        or lines[1] != "metric\tvalue"
    ):
        raise GlobalTraceBuildError("unsupported frozen-WSS native stats")
    metrics: dict[str, int] = {}
    volumes: dict[int, tuple[int, int | None]] = {}
    in_volumes = False
    for line in lines[2:]:
        fields = line.split("\t")
        if fields == [
            "volume",
            "compact_volume_id",
            "write_request_count",
            "first_write_timestamp_us",
        ]:
            in_volumes = True
            continue
        try:
            if not in_volumes:
                if len(fields) != 2 or fields[0] in metrics:
                    raise ValueError
                metrics[fields[0]] = int(fields[1])
            else:
                if len(fields) != 4 or fields[0] != "volume":
                    raise ValueError
                compact_id = int(fields[1])
                requests = int(fields[2])
                first = int(fields[3]) if fields[3] else None
                if compact_id in volumes or requests < 0 or ((requests == 0) != (first is None)):
                    raise ValueError
                volumes[compact_id] = requests, first
        except ValueError as exc:
            raise GlobalTraceBuildError(
                f"invalid frozen-WSS native stats row: {line!r}"
            ) from exc
    required = {
        "start_us",
        "cutoff_us",
        "end_us",
        "catalog_volume_count",
        "catalog_total_pages",
        "bitmap_bytes",
        "reference_wss_pages",
        "window_source_records",
        "dropped_out_of_capacity_records",
        "prefix_source_requests",
        "prefix_host_pages",
        "post_source_requests",
        "post_host_pages",
        "post_fully_retained_requests",
        "post_partially_retained_requests",
        "post_excluded_requests",
        "post_retained_pages",
        "partial_output_fragments",
        "output_write_request_count",
        "first_write_timestamp_us",
        "last_write_timestamp_us",
    }
    if not required <= metrics.keys() or not volumes:
        raise GlobalTraceBuildError("frozen-WSS native stats are incomplete")
    if metrics["output_write_request_count"] != sum(value[0] for value in volumes.values()):
        raise GlobalTraceBuildError("frozen-WSS per-Volume request counts disagree")
    expected_output = (
        metrics["prefix_source_requests"]
        + metrics["post_fully_retained_requests"]
        + metrics["partial_output_fragments"]
    )
    if metrics["output_write_request_count"] != expected_output:
        raise GlobalTraceBuildError("frozen-WSS output request accounting disagrees")
    if (
        metrics["post_fully_retained_requests"]
        + metrics["post_partially_retained_requests"]
        + metrics["post_excluded_requests"]
        != metrics["post_source_requests"]
    ):
        raise GlobalTraceBuildError("frozen-WSS post request accounting disagrees")
    return _NativeStats(metrics=metrics, volumes=volumes)


def _source_coverage(payload: Mapping[str, object]) -> tuple[int, int]:
    start = payload.get("coverage_start_us", payload.get("first_write_timestamp_us"))
    end = payload.get("coverage_end_us", payload.get("last_write_timestamp_us"))
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        raise GlobalTraceBuildError("source global trace has invalid coverage bounds")
    return start, end


def _manifest_payload(
    *,
    source_payload: Mapping[str, object],
    source_manifest_path: Path,
    source_trace_path: Path,
    artifacts: FrozenWssTraceArtifacts,
    stats: _NativeStats,
    start_us: int,
    cutoff_us: int,
    end_us: int,
) -> dict[str, object]:
    payload = json.loads(json.dumps(source_payload))
    metrics = stats.metrics
    volume_ids = {item["compact_volume_id"] for item in payload["volumes"]}
    if volume_ids != set(stats.volumes):
        raise GlobalTraceBuildError("frozen-WSS stats and source Volume cohorts disagree")
    for item in payload["volumes"]:
        requests, first = stats.volumes[item["compact_volume_id"]]
        item["write_request_count"] = requests
        item["first_write_timestamp_us"] = first
        item["first_write_timestamp"] = format_timestamp_us(first)
    first = metrics["first_write_timestamp_us"]
    last = metrics["last_write_timestamp_us"]
    payload.update({
        "arrived_volume_count": sum(requests > 0 for requests, _ in stats.volumes.values()),
        "write_request_count": metrics["output_write_request_count"],
        "first_write_timestamp_us": first,
        "first_write_timestamp": format_timestamp_us(first),
        "last_write_timestamp_us": last,
        "last_write_timestamp": format_timestamp_us(last),
        "coverage_start_us": start_us,
        "coverage_end_us": end_us,
        "coverage_semantics": "source_scanned_half_open_interval",
        "publish_mode": "native_staged_replace",
        "source_merge_mode": "frozen_wss_native_two_pass",
        "artifacts": {
            "trace": artifacts.trace.trace_path.name,
            "arrivals": artifacts.trace.arrivals_path.name,
            "time_index": artifacts.trace.time_index_path.name,
            "reference_wss": artifacts.reference_wss_path.name,
            "derivation_stats": artifacts.native_stats_path.name,
        },
        "derivation": {
            "schema": FROZEN_WSS_DERIVATION_SCHEMA,
            "source_manifest": {
                "bytes": source_manifest_path.stat().st_size,
                "sha256": _sha256(source_manifest_path),
            },
            "source_trace_bytes": source_trace_path.stat().st_size,
            "window": {
                "start_us": start_us,
                "cutoff_us": cutoff_us,
                "end_us": end_us,
                "semantics": "half_open",
            },
            "membership": "exact_4KiB_pages_touched_in_prefix",
            "prefix": "accepted_requests_preserved_byte_for_byte",
            "post_prefix": "only_frozen_WSS_touched_pages_retained",
            "partial_request_rule": (
                "emit_exact_sector_intersections_for_each_contiguous_retained_4KiB_run"
            ),
            "requests_expanded_to_4k": False,
            "reference_wss_pages": metrics["reference_wss_pages"],
            "source_window_records": metrics["window_source_records"],
            "dropped_out_of_capacity_records": metrics["dropped_out_of_capacity_records"],
            "prefix_host_pages": metrics["prefix_host_pages"],
            "post_host_pages": metrics["post_host_pages"],
            "post_retained_pages": metrics["post_retained_pages"],
            "post_partially_retained_requests": metrics[
                "post_partially_retained_requests"
            ],
        },
    })
    return payload


def build_frozen_wss_trace(
    *,
    source_manifest_path: Path | str,
    output_path: Path | str,
    start_us: int,
    cutoff_us: int,
    end_us: int,
    native_binary: Path | str = DEFAULT_NATIVE_BINARY,
    build_native: bool = True,
    index_interval_seconds: int = 3600,
    progress_every_records: int = 1_000_000,
    overwrite: bool = False,
    segments_by_volume: Mapping[int, Sequence[int]] | None = None,
    segment_size_gb: int = 10,
) -> FrozenWssTraceArtifacts:
    """Publish one standalone global trace with a prefix-frozen address space."""

    if (
        type(start_us) is not int
        or type(cutoff_us) is not int
        or type(end_us) is not int
        or not 0 <= start_us < cutoff_us < end_us
    ):
        raise GlobalTraceBuildError("start/cutoff/end must be ordered timestamps")
    if index_interval_seconds <= 0 or progress_every_records <= 0:
        raise GlobalTraceBuildError("index and progress intervals must be positive")
    source_manifest_path = Path(source_manifest_path).resolve()
    source = load_global_trace_manifest(source_manifest_path)
    source_payload = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    coverage_start, coverage_end = _source_coverage(source_payload)
    if coverage_start > start_us or coverage_end < end_us:
        raise GlobalTraceBuildError(
            "source global trace does not cover the requested frozen-WSS window"
        )
    output = Path(output_path).resolve()
    trace_artifacts = artifact_paths(output)
    published = FrozenWssTraceArtifacts(
        trace=trace_artifacts,
        reference_wss_path=_reference_path(output),
        native_stats_path=_native_stats_path(output),
    )
    final_paths = (
        trace_artifacts.trace_path,
        trace_artifacts.manifest_path,
        trace_artifacts.arrivals_path,
        trace_artifacts.time_index_path,
        published.reference_wss_path,
        published.native_stats_path,
    )
    if source.trace_path in final_paths or source_manifest_path in final_paths:
        raise GlobalTraceBuildError("frozen-WSS output must not overwrite its source")
    existing = [path for path in final_paths if path.exists()]
    if existing and not overwrite:
        raise GlobalTraceBuildError(
            "frozen-WSS artifacts already exist; pass overwrite=True: "
            + ", ".join(map(str, existing))
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    binary = resolve_frozen_wss_binary(native_binary, build_native=build_native)
    if segments_by_volume is not None:
        require_segment_selection(binary)
    staging = {path: _staging(path) for path in final_paths}
    for path in staging.values():
        path.unlink(missing_ok=True)

    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{output.name}.frozen-wss-",
            dir=output.parent,
        ) as raw_work:
            work = Path(raw_work)
            catalog_path = work / "catalog.tsv"
            total_pages = _write_catalog(catalog_path, source_payload)
            command = [
                str(binary),
                "--trace", str(source.trace_path),
                "--catalog", str(catalog_path),
                "--bitmap", str(work / "wss.bitmap"),
                "--output-trace", str(staging[trace_artifacts.trace_path]),
                "--arrivals", str(staging[trace_artifacts.arrivals_path]),
                "--time-index", str(staging[trace_artifacts.time_index_path]),
                "--stats", str(staging[published.native_stats_path]),
                "--start-us", str(start_us),
                "--cutoff-us", str(cutoff_us),
                "--end-us", str(end_us),
                "--index-interval-seconds", str(index_interval_seconds),
                "--progress-every-records", str(progress_every_records),
            ]
            selection = None
            if segments_by_volume is not None:
                selection_path = work / "segments.tsv"
                selection = write_frozen_segment_selection(
                    selection_path, source_payload, segments_by_volume, segment_size_gb=segment_size_gb)
                command.extend(("--segment-selection", str(selection_path)))
            try:
                subprocess.run(command, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise GlobalTraceBuildError("frozen-WSS native trace build failed") from exc
            stats = _read_native_stats(staging[published.native_stats_path])
            if stats.metrics["catalog_total_pages"] != total_pages:
                raise GlobalTraceBuildError("native frozen-WSS catalog size disagrees")
            reference = {
                "schema": FROZEN_WSS_REFERENCE_SCHEMA,
                "status": "complete",
                "units": "4KiB touched pages",
                "reference_wss_pages": stats.metrics["reference_wss_pages"],
                "workload": {
                    "unique_live_blocks": stats.metrics["reference_wss_pages"],
                },
                "freeze_window": {
                    "start_us": start_us,
                    "cutoff_us": cutoff_us,
                    "semantics": "half_open",
                },
                "source_manifest": {
                    "bytes": source_manifest_path.stat().st_size,
                    "sha256": _sha256(source_manifest_path),
                },
            }
            staging[published.reference_wss_path].write_text(
                json.dumps(reference, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
            manifest = _manifest_payload(
                source_payload=source_payload,
                source_manifest_path=source_manifest_path,
                source_trace_path=source.trace_path,
                artifacts=published,
                stats=stats,
                start_us=start_us,
                cutoff_us=cutoff_us,
                end_us=end_us,
            )
            manifest["derivation"]["native_filter_sha256"] = _sha256(binary)
            if selection is not None:
                manifest["derivation"]["selection_scope"] = "explicit_complete_segment_subset"
                manifest["derivation"]["segment_selection"] = selection
                manifest["derivation"]["selection_source_records"] = stats.metrics["selection_source_records"]
                manifest["derivation"]["selected_source_records"] = stats.metrics["selected_source_records"]
                manifest["derivation"]["bitmap_bytes"] = stats.metrics["bitmap_bytes"]
            staging[trace_artifacts.manifest_path].write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )

        trace_artifacts.manifest_path.unlink(missing_ok=True)
        for path in (
            trace_artifacts.trace_path,
            trace_artifacts.arrivals_path,
            trace_artifacts.time_index_path,
            published.reference_wss_path,
            published.native_stats_path,
        ):
            staging[path].replace(path)
        staging[trace_artifacts.manifest_path].replace(trace_artifacts.manifest_path)
        load_global_trace_manifest(trace_artifacts.manifest_path)
    except BaseException:
        for path in staging.values():
            path.unlink(missing_ok=True)
        raise
    return published


__all__ = [
    "DEFAULT_NATIVE_BINARY",
    "FROZEN_WSS_DERIVATION_SCHEMA",
    "FROZEN_WSS_REFERENCE_SCHEMA",
    "FrozenWssTraceArtifacts",
    "build_frozen_wss_trace",
    "resolve_frozen_wss_binary",
]
