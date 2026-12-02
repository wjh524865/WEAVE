"""Frozen Volume geometry used by global-trace cluster replay."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from weave.placement.model import SegmentSpec
from weave.simulator.address import LBA_BITS, MAX_NUMERIC_DISK_ID
from weave.trace.catalog import segments_for_capacity_gb
from weave.trace.global_trace import CHUNK_SIZE_SECTORS, GlobalTraceRecord, load_global_trace_manifest


SECTORS_PER_4K = 8
BLOCKS_PER_GIB = (1024 ** 3) // 4096
CHUNK_SIZE_BLOCKS = CHUNK_SIZE_SECTORS // SECTORS_PER_4K


@dataclass(frozen=True)
class VolumeLayout:
    compact_volume_id: int
    volume_id: str
    disk_size_gb: int
    segment_count: int
    nominal_segment_capacity_blocks: int

    @property
    def total_blocks(self) -> int:
        return self.disk_size_gb * BLOCKS_PER_GIB

    def segment_id(self, segment_index: int) -> str:
        if not 0 <= segment_index < self.segment_count:
            raise ValueError("segment index is outside Volume layout")
        return f"{self.volume_id}/seg_{segment_index:03d}"

    def segment_index_for_lba(self, lba_sectors: int) -> int:
        if lba_sectors < 0:
            raise ValueError("LBA must be non-negative")
        return (lba_sectors // CHUNK_SIZE_SECTORS) % self.segment_count

    def segment_specs(self) -> tuple[SegmentSpec, ...]:
        return tuple(
            SegmentSpec(
                volume_id=self.volume_id,
                segment_index=index,
                # Global replay has no per-Segment temp artifact. This stable
                # logical path is identity-only and is never opened.
                temp_path=Path(self.volume_id) / f"seg_{index:03d}.global",
                allocated_capacity_blocks=self.nominal_segment_capacity_blocks,
            )
            for index in range(self.segment_count)
        )


@dataclass(frozen=True)
class RoutedWrite:
    timestamp_us: int
    compact_volume_id: int
    segment_id: str
    lba_4k: int
    length_4k: int


@dataclass(frozen=True)
class GlobalTraceCatalog:
    volumes: Mapping[int, VolumeLayout]
    segment_size_gb: int
    time_index_path: Path

    @classmethod
    def load(
        cls,
        manifest_path: Path | str,
        *,
        segment_size_gb: int,
        trace_path: Path | str | None = None,
    ) -> "GlobalTraceCatalog":
        if segment_size_gb <= 0:
            raise ValueError("segment_size_gb must be positive")
        path = Path(manifest_path)
        manifest = load_global_trace_manifest(path, trace_path=trace_path)

        layouts: dict[int, VolumeLayout] = {}
        volume_ids: set[str] = set()
        for item in manifest.volumes:
            compact_id = item.compact_volume_id
            volume_id = item.volume_id
            disk_size_gb = item.disk_size_gb
            if compact_id > MAX_NUMERIC_DISK_ID:
                raise ValueError("invalid global trace Volume entry")
            if compact_id in layouts or volume_id in volume_ids:
                raise ValueError("duplicate Volume in global trace manifest")
            layouts[compact_id] = VolumeLayout(
                compact_volume_id=compact_id,
                volume_id=volume_id,
                disk_size_gb=disk_size_gb,
                segment_count=segments_for_capacity_gb(
                    disk_size_gb,
                    segment_size_gb,
                ),
                nominal_segment_capacity_blocks=(
                    segment_size_gb * BLOCKS_PER_GIB
                ),
            )
            if layouts[compact_id].total_blocks > (1 << LBA_BITS):
                raise ValueError(
                    f"Volume {volume_id} exceeds simulator LBA namespace"
                )
            volume_ids.add(volume_id)
        return cls(
            volumes=layouts,
            segment_size_gb=segment_size_gb,
            time_index_path=manifest.time_index_path,
        )

    def volume(self, compact_volume_id: int) -> VolumeLayout:
        try:
            return self.volumes[compact_volume_id]
        except KeyError as exc:
            raise ValueError(
                f"global trace references unknown compact Volume "
                f"{compact_volume_id}"
            ) from exc

    def request_within_capacity(self, record: GlobalTraceRecord) -> bool:
        """Return whether the complete request fits its declared Volume."""

        layout = self.volume(record.compact_volume_id)
        if record.lba_sectors < 0 or record.length_sectors <= 0:
            raise ValueError("global write extent must be positive")
        final_sector = record.lba_sectors + record.length_sectors - 1
        return final_sector < layout.total_blocks * SECTORS_PER_4K

    def route(self, record: GlobalTraceRecord) -> RoutedWrite:
        layout = self.volume(record.compact_volume_id)
        final_sector = record.lba_sectors + record.length_sectors - 1
        if (
            record.lba_sectors // CHUNK_SIZE_SECTORS
            != final_sector // CHUNK_SIZE_SECTORS
        ):
            raise ValueError("global write crosses a 1 MiB chunk")
        first_page = record.lba_sectors // SECTORS_PER_4K
        final_page = final_sector // SECTORS_PER_4K
        if not self.request_within_capacity(record):
            raise ValueError(
                f"global write exceeds Volume {layout.volume_id} capacity"
            )
        segment_index = layout.segment_index_for_lba(record.lba_sectors)
        return RoutedWrite(
            timestamp_us=record.timestamp_us,
            compact_volume_id=record.compact_volume_id,
            segment_id=layout.segment_id(segment_index),
            lba_4k=first_page,
            length_4k=final_page - first_page + 1,
        )


__all__ = [
    "CHUNK_SIZE_BLOCKS",
    "GlobalTraceCatalog",
    "RoutedWrite",
    "SECTORS_PER_4K",
    "VolumeLayout",
]
