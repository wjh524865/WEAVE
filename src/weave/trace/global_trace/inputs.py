"""Global-build-specific wrappers for catalog-backed raw Volume CSVs."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterator, Sequence

from weave.trace.volume_csv import CatalogVolume, VolumeCsvError, VolumeStats, format_timestamp_us, iter_parsed_volume_writes, snapshot_trace_file
from weave.trace.global_trace.format import GlobalTraceRecord


class UnsortedVolumeError(VolumeCsvError):
    """One Volume contains a write earlier than its preceding write."""

    def __init__(
        self,
        compact_volume_id: int,
        volume_id: str,
        trace_path: Path | str,
        previous_line_number: int,
        previous_timestamp_us: int,
        current_line_number: int,
        current_timestamp_us: int,
    ) -> None:
        self.compact_volume_id = compact_volume_id
        self.volume_id = volume_id
        self.trace_path = Path(trace_path)
        self.previous_line_number = previous_line_number
        self.previous_timestamp_us = previous_timestamp_us
        self.current_line_number = current_line_number
        self.current_timestamp_us = current_timestamp_us
        super().__init__(
            f"write timestamps are not sorted for volume {volume_id!r} "
            f"(compact_volume_id={compact_volume_id}) in {self.trace_path}: "
            f"previous write at line {previous_line_number} has timestamp "
            f"{format_timestamp_us(previous_timestamp_us)} "
            f"({previous_timestamp_us} us), but current write at line "
            f"{current_line_number} has timestamp "
            f"{format_timestamp_us(current_timestamp_us)} "
            f"({current_timestamp_us} us)"
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Preserve structured fields across ``ProcessPoolExecutor``."""

        return (
            type(self),
            (
                self.compact_volume_id,
                self.volume_id,
                self.trace_path,
                self.previous_line_number,
                self.previous_timestamp_us,
                self.current_line_number,
                self.current_timestamp_us,
            ),
        )


def apply_trace_repairs(
    entries: Sequence[CatalogVolume],
    repair_dir: Path | None,
) -> list[CatalogVolume]:
    """Overlay prepared files only for global-trace construction."""

    if repair_dir is None:
        return list(entries)
    repaired: list[CatalogVolume] = []
    for volume in entries:
        repair_path = repair_dir / f"{volume.volume_id}.csv"
        repaired.append(
            replace(
                volume,
                trace_path=(
                    repair_path if repair_path.is_file() else volume.trace_path
                ),
            )
        )
    return repaired


def iter_volume_writes(
    volume: CatalogVolume,
    stats: VolumeStats,
) -> Iterator[GlobalTraceRecord]:
    """Stream strict writes accepted by the canonical global-trace builder."""

    source_identity = snapshot_trace_file(volume.trace_path)
    try:
        handle = volume.trace_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        )
    except OSError as exc:
        raise VolumeCsvError(f"cannot open trace {volume.trace_path}") from exc

    def reject_regression(
        previous_line_number: int,
        previous_timestamp_us: int,
        current_line_number: int,
        current_timestamp_us: int,
    ) -> None:
        raise UnsortedVolumeError(
            compact_volume_id=volume.compact_volume_id,
            volume_id=volume.volume_id,
            trace_path=volume.trace_path,
            previous_line_number=previous_line_number,
            previous_timestamp_us=previous_timestamp_us,
            current_line_number=current_line_number,
            current_timestamp_us=current_timestamp_us,
        )

    with handle:
        for parsed in iter_parsed_volume_writes(
            volume,
            stats,
            handle,
            require_single_chunk=True,
            on_timestamp_regression=reject_regression,
        ):
            yield GlobalTraceRecord(
                timestamp_us=parsed.timestamp_us,
                compact_volume_id=volume.compact_volume_id,
                lba_sectors=parsed.lba_sectors,
                length_sectors=parsed.length_sectors,
            )
    if snapshot_trace_file(volume.trace_path) != source_identity:
        raise VolumeCsvError(
            f"source trace changed during build: {volume.trace_path}"
        )
