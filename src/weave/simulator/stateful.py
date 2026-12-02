"""Checkpointed single-SSD event replay for cluster orchestration."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import subprocess
from typing import Iterable, Iterator, Sequence

from weave.simulator.address import LBA_BITS, MAX_NUMERIC_DISK_ID
from weave.simulator.config import LOGICAL_BLOCK_SIZE_BYTES, SimulatorConfig, internal_policy_arguments
from weave.simulator.result import SimulationResult, parse_simulator_output


SSD_EVENT_SCHEMA = "wasp-ssd-events-v2"
SSD_EVENT_HEADER = b"WASPSEV2"
_EVENT_RECORD = struct.Struct("<B3xIQQ")
_EVENT_KIND_TO_CODE = {"W": 1, "M": 2, "D": 3}
LIVE_PAGES_HEADER = (
    f"# wasp-live-pages-v2 block_size_bytes={LOGICAL_BLOCK_SIZE_BYTES} "
    "record_bytes=16 encoding=native_u64_vba_length\n"
)
LIVE_COUNT_LAYOUT_HEADER = "# wasp-live-count-layout-v1\n"
LIVE_COUNTS_HEADER = "# wasp-live-counts-v1 block_size_bytes=4096\n"
LIVE_SEGMENT_SELECTION_HEADER = "# wasp-live-segment-selection-v1\n"
SELECTED_LIVE_PAGES_HEADER = (
    "# wasp-selected-live-pages-v1 block_size_bytes=4096 "
    "record_bytes=20 encoding=native_u32_move_u64_vba_length\n"
)
_LIVE_EXTENT_RECORD = struct.Struct("=QQ")
_SELECTED_LIVE_EXTENT_RECORD = struct.Struct("=IQQ")
_LBA_LIMIT = 1 << LBA_BITS
_EVENT_RESULT_RE = re.compile(
    r"^event_replay_json:\s*(\{.*\})$",
    re.MULTILINE,
)
_EVENT_TIMING_RE = re.compile(
    r"^event_timing_json:\s*(\{.*\})$",
    re.MULTILINE,
)
_CHECKPOINT_SELECTION_RE = re.compile(
    r"^checkpoint_selection_json:\s*(\{.*\})$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class SSDEvent:
    """One ordered host-write, migration-write, or invalidation extent."""

    kind: str
    disk_num: int
    lba_4k: int
    length_4k: int

    def __post_init__(self) -> None:
        if self.kind not in {"W", "M", "D"}:
            raise ValueError(f"unsupported SSD event kind {self.kind!r}")
        if self.disk_num < 0 or self.lba_4k < 0 or self.length_4k <= 0:
            raise ValueError("SSD event address values are invalid")
        if self.disk_num > MAX_NUMERIC_DISK_ID:
            raise ValueError("SSD event disk_num exceeds the encoded limit")
        if self.lba_4k + self.length_4k > _LBA_LIMIT:
            raise ValueError("SSD event extent exceeds the encoded LBA limit")


@dataclass(frozen=True)
class LivePageExtent:
    disk_num: int
    lba_4k: int
    length_4k: int


@dataclass(frozen=True)
class LivePageCount:
    compact_volume_id: int
    segment_index: int
    live_pages: int


@dataclass(frozen=True)
class SelectedLivePageExtent:
    move_index: int
    disk_num: int
    lba_4k: int
    length_4k: int


@dataclass(frozen=True)
class StatefulSimulationResult:
    simulation: SimulationResult
    event_metrics: dict[str, int | bool]
    timing_metrics: dict[str, int | float | str]
    checkpoint_path: Path | None
    live_pages_path: Path | None
    live_counts_path: Path | None
    mechanism_metrics: dict[str, object] | None = None
    mechanism_path: Path | None = None
    exposure_metrics: dict[str, object] | None = None
    exposure_path: Path | None = None
    adaptive_metrics: dict[str, object] | None = None
    adaptive_path: Path | None = None
    ru_metrics: dict[str, object] | None = None
    ru_prefix: Path | None = None

    def require_success(self) -> "StatefulSimulationResult":
        self.simulation.require_success()
        if not self.event_metrics:
            raise RuntimeError("SSD event replay omitted event_replay_json")
        if not self.timing_metrics:
            raise RuntimeError("SSD event replay omitted event_timing_json")
        if self.mechanism_path is not None and self.mechanism_metrics is None:
            raise RuntimeError("SSD event replay omitted GC mechanism diagnostics")
        if self.exposure_path is not None and self.exposure_metrics is None:
            raise RuntimeError("SSD event replay omitted GC exposure diagnostics")
        if self.adaptive_path is not None and self.adaptive_metrics is None:
            raise RuntimeError("SSD event replay omitted adaptive mechanism diagnostics")
        if self.ru_prefix is not None and self.ru_metrics is None:
            raise RuntimeError("SSD event replay omitted RU lifecycle diagnostics")
        return self


class SSDEventWriter:
    """Streaming writer used while one global-trace epoch is routed."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._handle = None
        self.count = 0

    def __enter__(self) -> "SSDEventWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("wb")
        self._handle.write(SSD_EVENT_HEADER)
        return self

    def append(self, event: SSDEvent) -> None:
        if self._handle is None:
            raise RuntimeError("SSD event writer is not open")
        self._handle.write(_EVENT_RECORD.pack(
            _EVENT_KIND_TO_CODE[event.kind],
            event.disk_num,
            event.lba_4k,
            event.length_4k,
        ))
        self.count += 1

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def write_event_file(path: Path | str, events: Iterable[SSDEvent]) -> int:
    """Write a strict ordered event file and return its record count."""

    with SSDEventWriter(path) as writer:
        for event in events:
            writer.append(event)
        return writer.count


def iter_event_file(path: Path | str) -> Iterator[SSDEvent]:
    """Stream strict W/M/D records using the existing event/address contract."""

    event_path = Path(path)
    with event_path.open("rb") as handle:
        if handle.read(len(SSD_EVENT_HEADER)) != SSD_EVENT_HEADER:
            raise ValueError(f"invalid SSD event header: {event_path}")
        while True:
            payload = handle.read(_EVENT_RECORD.size)
            if not payload:
                return
            if len(payload) != _EVENT_RECORD.size:
                raise ValueError(f"truncated SSD event record: {event_path}")
            if payload[1:4] != b"\x00\x00\x00":
                raise ValueError(f"invalid SSD event padding: {event_path}")
            kind, disk_num, lba, length = _EVENT_RECORD.unpack(payload)
            if kind not in (1, 2, 3):
                raise ValueError(f"invalid SSD event kind: {event_path}")
            yield SSDEvent(("W", "M", "D")[kind - 1], disk_num, lba, length)


def iter_live_page_extents(path: Path | str) -> Iterator[LivePageExtent]:
    """Read the coalesced logical live-page index exported by one SSD."""

    live_path = Path(path)
    with live_path.open("rb") as handle:
        if handle.readline() != LIVE_PAGES_HEADER.encode("ascii"):
            raise ValueError(f"invalid live-page index header: {live_path}")
        previous_end_by_disk: dict[int, int] = {}
        previous_disk = -1
        record_index = 0
        while True:
            payload = handle.read(_LIVE_EXTENT_RECORD.size)
            if not payload:
                break
            record_index += 1
            if len(payload) != _LIVE_EXTENT_RECORD.size:
                raise ValueError(
                    f"truncated live-page extent at {live_path} record "
                    f"{record_index}"
                )
            first_vba, length_4k = _LIVE_EXTENT_RECORD.unpack(payload)
            disk_num = first_vba >> LBA_BITS
            lba_4k = first_vba & (_LBA_LIMIT - 1)
            extent = LivePageExtent(disk_num, lba_4k, length_4k)
            if (
                extent.disk_num > MAX_NUMERIC_DISK_ID
                or extent.length_4k <= 0
                or extent.lba_4k + extent.length_4k > _LBA_LIMIT
            ):
                raise ValueError(
                    f"invalid live-page extent at {live_path} record "
                    f"{record_index}"
                )
            if extent.disk_num < previous_disk:
                raise ValueError(f"live-page index is not sorted: {live_path}")
            previous_end = previous_end_by_disk.get(extent.disk_num)
            if previous_end is not None and extent.lba_4k <= previous_end:
                raise ValueError(
                    f"live-page extents overlap or are not coalesced: {live_path}"
                )
            previous_end_by_disk[extent.disk_num] = (
                extent.lba_4k + extent.length_4k
            )
            previous_disk = extent.disk_num
            yield extent


def write_live_count_layout(
    path: Path | str,
    segment_counts_by_volume: dict[int, int] | Iterable[tuple[int, int]],
) -> None:
    """Write the compact Volume geometry consumed by native live counting."""

    items = (
        segment_counts_by_volume.items()
        if isinstance(segment_counts_by_volume, dict)
        else segment_counts_by_volume
    )
    normalized = sorted((int(disk), int(count)) for disk, count in items)
    if (
        not normalized
        or len({disk for disk, _count in normalized}) != len(normalized)
        or any(disk < 0 or count <= 0 for disk, count in normalized)
    ):
        raise ValueError("live-count layout must contain unique positive Volumes")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="ascii", newline="") as handle:
        handle.write(LIVE_COUNT_LAYOUT_HEADER)
        handle.write("compact_volume_id\tsegment_count\n")
        for disk_num, segment_count in normalized:
            handle.write(f"{disk_num}\t{segment_count}\n")


def write_live_segment_selection(
    path: Path | str,
    rows: Iterable[tuple[int, int, int, int]],
) -> int:
    """Write move-to-Segment geometry for supported checkpoint scanning."""

    normalized = tuple(
        (int(move), int(disk), int(segment), int(count))
        for move, disk, segment, count in rows
    )
    if (
        not normalized
        or len({move for move, _disk, _segment, _count in normalized})
        != len(normalized)
        or len({(disk, segment) for _move, disk, segment, _count in normalized})
        != len(normalized)
        or any(
            move < 0 or disk < 0 or segment < 0 or count <= 0
            or segment >= count or disk > MAX_NUMERIC_DISK_ID
            for move, disk, segment, count in normalized
        )
    ):
        raise ValueError("live Segment selection rows are invalid or repeated")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="ascii", newline="") as handle:
        handle.write(LIVE_SEGMENT_SELECTION_HEADER)
        handle.write(
            "move_index\tcompact_volume_id\tsegment_index\tsegment_count\n"
        )
        for move, disk, segment, count in normalized:
            handle.write(f"{move}\t{disk}\t{segment}\t{count}\n")
    return len(normalized)


def iter_selected_live_page_extents(
    path: Path | str,
) -> Iterator[SelectedLivePageExtent]:
    """Read selected extents ordered by move index and logical address."""

    selected_path = Path(path)
    with selected_path.open("rb") as handle:
        if handle.readline() != SELECTED_LIVE_PAGES_HEADER.encode("ascii"):
            raise ValueError(
                f"invalid selected live-page header: {selected_path}"
            )
        previous: tuple[int, int] | None = None
        while True:
            payload = handle.read(_SELECTED_LIVE_EXTENT_RECORD.size)
            if not payload:
                break
            if len(payload) != _SELECTED_LIVE_EXTENT_RECORD.size:
                raise ValueError(
                    f"truncated selected live-page extent: {selected_path}"
                )
            move_index, first_vba, length_4k = (
                _SELECTED_LIVE_EXTENT_RECORD.unpack(payload)
            )
            disk_num = first_vba >> LBA_BITS
            lba_4k = first_vba & (_LBA_LIMIT - 1)
            key = (move_index, first_vba)
            if (
                disk_num > MAX_NUMERIC_DISK_ID
                or length_4k <= 0
                or lba_4k + length_4k > _LBA_LIMIT
                or (previous is not None and key <= previous)
            ):
                raise ValueError(
                    f"invalid or unsorted selected live-page extent: "
                    f"{selected_path}"
                )
            previous = key
            yield SelectedLivePageExtent(
                move_index, disk_num, lba_4k, length_4k
            )


def iter_live_page_counts(path: Path | str) -> Iterator[LivePageCount]:
    """Read sparse native per-Segment live-page counts for one SSD."""

    count_path = Path(path)
    with count_path.open("r", encoding="ascii", newline="") as handle:
        if handle.readline() != LIVE_COUNTS_HEADER:
            raise ValueError(f"invalid live-count header: {count_path}")
        if handle.readline() != "compact_volume_id\tsegment_index\tlive_pages\n":
            raise ValueError(f"invalid live-count columns: {count_path}")
        previous: tuple[int, int] | None = None
        for line_number, line in enumerate(handle, start=3):
            try:
                disk_num, segment_index, live_pages = map(
                    int, line.rstrip("\n").split("\t")
                )
            except ValueError as exc:
                raise ValueError(
                    f"invalid live-count row at {count_path}:{line_number}"
                ) from exc
            key = (disk_num, segment_index)
            if (
                disk_num < 0
                or segment_index < 0
                or live_pages <= 0
                or (previous is not None and key <= previous)
            ):
                raise ValueError(
                    f"invalid/unsorted live-count row at "
                    f"{count_path}:{line_number}"
                )
            previous = key
            yield LivePageCount(disk_num, segment_index, live_pages)


def _event_metrics(output: str) -> dict[str, int | bool]:
    match = _EVENT_RESULT_RE.search(output)
    if match is None:
        return {}
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    integer_fields = (
        "records",
        "prefill_source_pages",
        "prefill_pages",
        "host_pages",
        "host_write_blocks",
        "migration_write_blocks",
        "gc_write_blocks",
        "invalidated_pages",
        "live_pages_before",
        "live_pages_after",
        "measurement_start_host_pages",
    )
    if any(type(payload.get(field)) is not int for field in integer_fields):
        return {}
    if type(payload.get("phase_counts_valid")) is not bool:
        return {}
    result: dict[str, int | bool] = {
        field: payload[field] for field in integer_fields
    }
    result["phase_counts_valid"] = payload["phase_counts_valid"]
    phase_fields = (
        "warmup_host_write_blocks",
        "warmup_gc_write_blocks",
        "warmup_live_pages_after",
        "measurement_host_write_blocks",
        "measurement_gc_write_blocks",
        "measurement_live_pages_before",
        "measurement_live_pages_after",
    )
    if payload["phase_counts_valid"]:
        if any(type(payload.get(field)) is not int for field in phase_fields):
            return {}
        result.update({field: payload[field] for field in phase_fields})
    elif any(field in payload for field in phase_fields):
        return {}
    return result


def _timing_metrics(output: str) -> dict[str, int | float | str]:
    match = _EVENT_TIMING_RE.search(output)
    if match is None:
        return {}
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "ssd-simulator-event-timing-v1"
    ):
        return {}
    if any(
        not isinstance(value, (int, float, str)) or isinstance(value, bool)
        for value in payload.values()
    ):
        return {}
    return payload


def run_event_files(
    event_paths: Sequence[Path | str],
    *,
    config: SimulatorConfig,
    checkpoint_out: Path | str | None,
    discard_final_state: bool = False,
    checkpoint_in: Path | str | None = None,
    live_pages_out: Path | str | None = None,
    live_counts_layout: Path | str | None = None,
    live_counts_out: Path | str | None = None,
    gc_mechanism_labels: Path | str | None = None,
    gc_mechanism_out: Path | str | None = None,
    gc_exposure_out: Path | str | None = None,
    adaptive_mechanism_out: Path | str | None = None,
    ru_clock_file: Path | str | None = None,
    ru_samples_file: Path | str | None = None,
    ru_diagnostics_prefix: Path | str | None = None,
    prefill_event_paths: Sequence[Path | str] = (),
    prefill_online_events: bool = False,
    measurement_start_host_pages: int | None = None,
) -> StatefulSimulationResult:
    """Advance one SSD over ordered event files from one immutable checkpoint."""

    config.validate()
    ru_paths = (ru_clock_file, ru_samples_file, ru_diagnostics_prefix)
    ru_prefix = Path(ru_diagnostics_prefix) if ru_diagnostics_prefix is not None else None
    if any(p is not None for p in ru_paths):
        if (any(p is None for p in ru_paths) or checkpoint_in is not None or
                not prefill_event_paths or config.internal_placement not in {"sepbit", "sepgc"}):
            raise ValueError("RU diagnostics require all three paths and empty-start prefilled SepBIT/SepGC")
        for suffix in (".ru.tsv", ".samples.tsv", ".summary.json"):
            if Path(str(ru_prefix) + suffix).exists():
                raise FileExistsError(str(ru_prefix) + suffix)
        ru_prefix.parent.mkdir(parents=True, exist_ok=True)
    if config.physical_capacity_blocks is None:
        raise ValueError("stateful replay requires fixed physical capacity")
    input_paths = tuple(Path(path) for path in event_paths)
    if not input_paths:
        raise ValueError("stateful replay requires at least one event file")
    placement = config.internal_placement.replace("-", "_")
    output_checkpoint = Path(checkpoint_out) if checkpoint_out is not None else None
    if output_checkpoint is None and not discard_final_state:
        raise ValueError(
            "event replay requires checkpoint_out or discard_final_state=True"
        )
    elif output_checkpoint is not None and discard_final_state:
        raise ValueError(
            "checkpoint_out and discard_final_state are mutually exclusive"
        )
    if discard_final_state and any(value is not None for value in (
        live_pages_out,
        live_counts_layout,
        live_counts_out,
    )):
        raise ValueError(
            "discard_final_state cannot produce checkpoint-derived live outputs"
        )
    prefill_paths = tuple(Path(path) for path in prefill_event_paths)
    if bool(prefill_paths) != (measurement_start_host_pages is not None):
        raise ValueError(
            "prefill_event_paths and measurement_start_host_pages must be supplied together"
        )
    if prefill_paths and checkpoint_in is not None:
        raise ValueError("event prefill requires an empty-start replay")
    if prefill_online_events and not prefill_paths:
        raise ValueError("prefill_online_events requires prefill_event_paths")
    if measurement_start_host_pages is not None and measurement_start_host_pages < 0:
        raise ValueError("measurement_start_host_pages must be non-negative")
    if output_checkpoint is not None:
        output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    live_path = Path(live_pages_out) if live_pages_out is not None else None
    if live_path is not None:
        live_path.parent.mkdir(parents=True, exist_ok=True)
    count_layout = (
        Path(live_counts_layout) if live_counts_layout is not None else None
    )
    count_path = Path(live_counts_out) if live_counts_out is not None else None
    if (count_layout is None) != (count_path is None):
        raise ValueError("live-count layout and output must be supplied together")
    if count_path is not None:
        count_path.parent.mkdir(parents=True, exist_ok=True)
    mechanism_labels = (
        Path(gc_mechanism_labels) if gc_mechanism_labels is not None else None
    )
    mechanism_path = (
        Path(gc_mechanism_out) if gc_mechanism_out is not None else None
    )
    if (mechanism_labels is None) != (mechanism_path is None):
        raise ValueError(
            "GC mechanism labels and output must be supplied together"
        )
    if mechanism_path is not None:
        if checkpoint_in is not None:
            raise ValueError(
                "GC mechanism diagnostics require an empty-start replay"
            )
        mechanism_path.parent.mkdir(parents=True, exist_ok=True)
        mechanism_path.unlink(missing_ok=True)
    exposure_path = Path(gc_exposure_out) if gc_exposure_out is not None else None
    if exposure_path is not None:
        if checkpoint_in is not None or placement not in {"round_robin", "sepgc", "sepbit"}:
            raise ValueError("GC exposure requires empty-start round_robin/SepGC/SepBIT replay")
        if exposure_path.exists():
            raise FileExistsError(exposure_path)
        exposure_path.parent.mkdir(parents=True, exist_ok=True)
    adaptive_path = (
        Path(adaptive_mechanism_out) if adaptive_mechanism_out is not None else None
    )
    if adaptive_path is not None:
        if checkpoint_in is not None or placement not in {"minos"}:
            raise ValueError(
                "adaptive mechanism diagnostics require empty-start MINOS replay"
            )
        adaptive_path.parent.mkdir(parents=True, exist_ok=True)
        adaptive_path.unlink(missing_ok=True)

    command = [str(config.binary)]
    if ru_prefix is not None:
        command.extend(["--ru-clock-file", str(ru_clock_file),
                        "--ru-samples-file", str(ru_samples_file),
                        "--ru-diagnostics-prefix", str(ru_prefix)])
    for input_path in input_paths:
        command.extend(["--event-file", str(input_path)])
    if output_checkpoint is not None:
        command.extend(["--checkpoint-out", str(output_checkpoint)])
    elif discard_final_state:
        command.append("--discard-final-state")
    command.extend([
        "--internal-placement",
        placement,
        "--gc-policy",
        config.gc_policy.replace("-", "_"),
        "--segment-size-blocks",
        str(config.segment_size_blocks),
        "--physical-capacity-blocks",
        str(config.physical_capacity_blocks),
        "--logical-block-size-bytes",
        str(LOGICAL_BLOCK_SIZE_BYTES),
    ])
    command.extend(internal_policy_arguments(config))
    if exposure_path is not None:
        command.extend(["--gc-exposure-out", str(exposure_path)])
    if adaptive_path is not None:
        command.extend(["--adaptive-mechanism-out", str(adaptive_path)])
    if checkpoint_in is not None:
        command.extend(["--checkpoint-in", str(Path(checkpoint_in))])
    for prefill_path in prefill_paths:
        command.extend(["--prefill-event-file", str(prefill_path)])
    if prefill_online_events:
        command.append("--prefill-online-events")
    if prefill_paths and measurement_start_host_pages is not None:
        command.extend([
            "--measurement-start-host-pages", str(measurement_start_host_pages)
        ])
    if live_path is not None:
        command.extend(["--live-pages-out", str(live_path)])
    if count_path is not None and count_layout is not None:
        command.extend([
            "--live-counts-layout", str(count_layout),
            "--live-counts-out", str(count_path),
        ])
    if mechanism_path is not None and mechanism_labels is not None:
        command.extend([
            "--gc-mechanism-labels", str(mechanism_labels),
            "--gc-mechanism-out", str(mechanism_path),
        ])
    if config.gc_trigger_free_segments is not None:
        command.extend([
            "--gc-trigger-free-segments",
            str(config.gc_trigger_free_segments),
        ])
    if config.vba_estimate is not None:
        command.extend(["--vba-estimate", str(config.vba_estimate)])
    if config.debug:
        command.append("--debug")

    process = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    output = process.stdout
    if process.stderr:
        if output and not output.endswith("\n"):
            output += "\n"
        output += process.stderr
    mechanism_metrics = None
    if process.returncode == 0 and mechanism_path is not None:
        try:
            candidate = json.loads(mechanism_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"invalid GC mechanism diagnostics: {mechanism_path}"
            ) from exc
        if (
            not isinstance(candidate, dict)
            or candidate.get("schema") != "wasp-gc-mechanism-v2"
        ):
            raise RuntimeError(
                f"invalid GC mechanism diagnostic schema: {mechanism_path}"
            )
        mechanism_metrics = candidate
    exposure_metrics = None
    if process.returncode == 0 and exposure_path is not None:
        try:
            candidate = json.loads(exposure_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid GC exposure diagnostics: {exposure_path}") from exc
        if not isinstance(candidate, dict) or candidate.get("schema") != "wasp-gc-exposure-v1":
            raise RuntimeError(f"invalid GC exposure schema: {exposure_path}")
        metrics = _event_metrics(output)
        for diagnostic_key, event_key in (
            ("host_pages", "host_write_blocks"),
            ("gc_pages", "gc_write_blocks"),
            ("warmup_gc_pages", "warmup_gc_write_blocks"),
            ("measurement_gc_pages", "measurement_gc_write_blocks"),
        ):
            if event_key in metrics and candidate.get(diagnostic_key) != metrics[event_key]:
                raise RuntimeError(f"GC exposure {diagnostic_key} disagrees with native counters")
        exposure_metrics = candidate
    adaptive_metrics = None
    if process.returncode == 0 and adaptive_path is not None:
        try:
            candidate = json.loads(adaptive_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid adaptive mechanism diagnostics: {adaptive_path}") from exc
        if not isinstance(candidate, dict) or candidate.get("schema") != "weave-minos-mechanism-v1":
            raise RuntimeError(f"invalid adaptive mechanism schema: {adaptive_path}")
        adaptive_metrics = candidate
    ru_metrics = None
    if process.returncode == 0 and ru_prefix is not None:
        candidate = json.loads(Path(str(ru_prefix) + ".summary.json").read_text(encoding="utf-8"))
        if candidate.get("schema") != "wasp.ru-lifecycle.v1" or candidate.get("status") != "complete":
            raise RuntimeError("invalid/incomplete RU lifecycle diagnostics")
        metrics = _event_metrics(output)
        for key, native in (("host_pages", "host_write_blocks"), ("gc_pages", "gc_write_blocks")):
            if candidate.get(key) != metrics.get(native):
                raise RuntimeError(f"RU diagnostic {key} disagrees with native counters")
        ru_metrics = candidate
    return StatefulSimulationResult(
        simulation=parse_simulator_output(process.returncode, output),
        event_metrics=_event_metrics(output),
        timing_metrics=_timing_metrics(output),
        checkpoint_path=output_checkpoint,
        live_pages_path=live_path,
        live_counts_path=count_path,
        mechanism_metrics=mechanism_metrics,
        mechanism_path=mechanism_path,
        exposure_metrics=exposure_metrics,
        exposure_path=exposure_path,
        adaptive_metrics=adaptive_metrics,
        adaptive_path=adaptive_path,
        ru_metrics=ru_metrics,
        ru_prefix=ru_prefix,
    )


def run_event_file(
    event_path: Path | str,
    *,
    config: SimulatorConfig,
    checkpoint_out: Path | str | None,
    discard_final_state: bool = False,
    checkpoint_in: Path | str | None = None,
    live_pages_out: Path | str | None = None,
    live_counts_layout: Path | str | None = None,
    live_counts_out: Path | str | None = None,
    gc_mechanism_labels: Path | str | None = None,
    gc_mechanism_out: Path | str | None = None,
    gc_exposure_out: Path | str | None = None,
    adaptive_mechanism_out: Path | str | None = None,
    ru_clock_file: Path | str | None = None,
    ru_samples_file: Path | str | None = None,
    ru_diagnostics_prefix: Path | str | None = None,
    prefill_event_paths: Sequence[Path | str] = (),
    prefill_online_events: bool = False,
    measurement_start_host_pages: int | None = None,
) -> StatefulSimulationResult:
    """Backward-compatible one-file form of :func:`run_event_files`."""

    return run_event_files(
        (event_path,),
        config=config,
        checkpoint_out=checkpoint_out,
        discard_final_state=discard_final_state,
        checkpoint_in=checkpoint_in,
        live_pages_out=live_pages_out,
        live_counts_layout=live_counts_layout,
        live_counts_out=live_counts_out,
        gc_mechanism_labels=gc_mechanism_labels,
        gc_mechanism_out=gc_mechanism_out,
        gc_exposure_out=gc_exposure_out,
        adaptive_mechanism_out=adaptive_mechanism_out,
        ru_clock_file=ru_clock_file,
        ru_samples_file=ru_samples_file,
        ru_diagnostics_prefix=ru_diagnostics_prefix,
        prefill_event_paths=prefill_event_paths,
        prefill_online_events=prefill_online_events,
        measurement_start_host_pages=measurement_start_host_pages,
    )


def extract_checkpoint_live_segments(
    checkpoint_path: Path | str,
    *,
    config: SimulatorConfig,
    selection_path: Path | str,
    output_path: Path | str,
) -> dict[str, int | str]:
    """Scan a supported checkpoint once and export selected live extents."""

    config.validate()
    if config.physical_capacity_blocks is None:
        raise ValueError("checkpoint extraction requires fixed physical capacity")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(config.binary),
        "--extract-checkpoint", str(Path(checkpoint_path)),
        "--live-segment-selection", str(Path(selection_path)),
        "--selected-live-pages-out", str(output),
        "--internal-placement", config.internal_placement.replace("-", "_"),
        "--gc-policy", config.gc_policy.replace("-", "_"),
        "--segment-size-blocks", str(config.segment_size_blocks),
        "--physical-capacity-blocks", str(config.physical_capacity_blocks),
        "--logical-block-size-bytes", str(LOGICAL_BLOCK_SIZE_BYTES),
    ]
    command.extend(internal_policy_arguments(config))
    if config.gc_trigger_free_segments is not None:
        command.extend([
            "--gc-trigger-free-segments",
            str(config.gc_trigger_free_segments),
        ])
    result = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    match = _CHECKPOINT_SELECTION_RE.search(result.stdout)
    if match is None:
        raise RuntimeError("checkpoint extraction omitted diagnostics")
    payload = json.loads(match.group(1))
    integer_fields = (
        "checkpoint_read_bytes",
        "metadata_entries_scanned",
        "selection_rows",
        "selected_live_pages",
        "selected_extent_records",
        "selected_extent_write_bytes",
    )
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "wasp-ssd-checkpoint-selection-v1"
        or any(type(payload.get(field)) is not int or payload[field] < 0
               for field in integer_fields)
    ):
        raise RuntimeError("checkpoint extraction returned invalid diagnostics")
    return payload


def inspect_checkpoint(
    checkpoint_path: Path | str,
    *,
    config: SimulatorConfig,
    live_pages_out: Path | str | None = None,
    live_counts_layout: Path | str | None = None,
    live_counts_out: Path | str | None = None,
) -> dict[str, int | str]:
    """Export checkpoint-derived metadata and return its exact native live total."""

    config.validate()
    if config.physical_capacity_blocks is None:
        raise ValueError("checkpoint inspection requires fixed physical capacity")
    live_path = Path(live_pages_out) if live_pages_out is not None else None
    count_layout = (
        Path(live_counts_layout) if live_counts_layout is not None else None
    )
    count_path = Path(live_counts_out) if live_counts_out is not None else None
    if live_path is None and count_path is None:
        raise ValueError("checkpoint inspection requires an output")
    if (count_layout is None) != (count_path is None):
        raise ValueError("live-count layout and output must be supplied together")
    for output in (live_path, count_path):
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(config.binary),
        "--inspect-checkpoint", str(Path(checkpoint_path)),
        "--internal-placement", config.internal_placement.replace("-", "_"),
        "--gc-policy", config.gc_policy.replace("-", "_"),
        "--segment-size-blocks", str(config.segment_size_blocks),
        "--physical-capacity-blocks", str(config.physical_capacity_blocks),
        "--logical-block-size-bytes", str(LOGICAL_BLOCK_SIZE_BYTES),
    ]
    command.extend(internal_policy_arguments(config))
    if live_path is not None:
        command.extend(["--live-pages-out", str(live_path)])
    if count_path is not None and count_layout is not None:
        command.extend([
            "--live-counts-layout", str(count_layout),
            "--live-counts-out", str(count_path),
        ])
    if config.gc_trigger_free_segments is not None:
        command.extend([
            "--gc-trigger-free-segments",
            str(config.gc_trigger_free_segments),
        ])
    if config.vba_estimate is not None:
        command.extend(["--vba-estimate", str(config.vba_estimate)])
    if config.debug:
        command.append("--debug")
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    match = re.search(r"^checkpoint_inspection_json:\s*(\{.*\})$", result.stdout, re.MULTILINE)
    if match is None:
        raise RuntimeError("checkpoint inspection omitted its exact live-page total")
    payload = json.loads(match.group(1))
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "wasp-ssd-checkpoint-inspection-v1"
        or type(payload.get("live_pages")) is not int
        or payload["live_pages"] < 0
    ):
        raise RuntimeError("checkpoint inspection returned an invalid live-page total")
    return payload


__all__ = [
    "LIVE_PAGES_HEADER",
    "LIVE_COUNT_LAYOUT_HEADER",
    "LIVE_COUNTS_HEADER",
    "SSD_EVENT_HEADER",
    "LivePageExtent",
    "LivePageCount",
    "SelectedLivePageExtent",
    "SSDEvent",
    "SSDEventWriter",
    "StatefulSimulationResult",
    "iter_event_file",
    "iter_live_page_extents",
    "iter_live_page_counts",
    "iter_selected_live_page_extents",
    "extract_checkpoint_live_segments",
    "inspect_checkpoint",
    "run_event_file",
    "run_event_files",
    "write_event_file",
    "write_live_count_layout",
    "write_live_segment_selection",
]
