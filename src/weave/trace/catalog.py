"""Volume catalog lookup and raw trace path discovery."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Iterable


DEFAULT_CATALOG_PATH = Path("data/volume_describe.csv")


class VolumeCatalog:
    """Read ``volume_describe.csv`` and expose stable volume metadata."""

    def __init__(self, catalog_path: Path | str = DEFAULT_CATALOG_PATH):
        self.path = Path(catalog_path)
        self._rows: dict[str, dict[str, str]] = {}
        if not self.path.exists():
            return
        with self.path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                volume_id = row.get("volume_id", "").strip()
                if volume_id:
                    self._rows[volume_id] = dict(row)

    def get_disk_size_gb(self, volume_id: str) -> int | None:
        row = self._rows.get(volume_id)
        if row is None:
            return None
        try:
            return int(row.get("DiskSize(GB)", ""))
        except (TypeError, ValueError):
            return None

    def get(self, volume_id: str) -> dict[str, str] | None:
        row = self._rows.get(volume_id)
        return dict(row) if row is not None else None

    def segments_for_volume(
        self,
        volume_id: str,
        segment_size_gb: int,
    ) -> int:
        disk_size_gb = self.get_disk_size_gb(volume_id)
        if disk_size_gb is None:
            raise KeyError(f"volume {volume_id!r} is absent from {self.path}")
        return segments_for_capacity_gb(disk_size_gb, segment_size_gb)

    def __contains__(self, volume_id: object) -> bool:
        return volume_id in self._rows

    def __len__(self) -> int:
        return len(self._rows)


def resolve_csv_paths(inputs: Iterable[str | Path]) -> list[Path]:
    """Resolve files/directories to a deterministic, deduplicated CSV list."""

    resolved: dict[str, Path] = {}
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            for candidate in sorted(path.glob("*.csv")):
                if candidate.name != DEFAULT_CATALOG_PATH.name:
                    resolved[str(candidate.resolve())] = candidate
        elif path.is_file():
            resolved[str(path.resolve())] = path
        else:
            print(f"warning: input path does not exist: {path}", file=sys.stderr)
    return [resolved[key] for key in sorted(resolved)]


def segments_for_capacity_gb(
    disk_size_gb: int,
    segment_size_gb: int,
) -> int:
    """Return the capacity-derived theoretical Placement Segment count."""

    if disk_size_gb <= 0:
        raise ValueError("disk_size_gb must be positive")
    if segment_size_gb <= 0:
        raise ValueError("segment_size_gb must be positive")
    return (disk_size_gb + segment_size_gb - 1) // segment_size_gb
