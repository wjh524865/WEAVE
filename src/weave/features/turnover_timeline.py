"""Read-only access to cluster-turnover-aligned Segment invalidation cohorts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np


TIMELINE_SCHEMA = "wasp-turnover-invalidation-timeline-v1"


def cohort_dtype(max_age_slots: int) -> np.dtype:
    if type(max_age_slots) is not int or max_age_slots <= 0:
        raise ValueError("max_age_slots must be a positive integer")
    return np.dtype([
        ("segment_ordinal", "<u4"),
        ("birth_slot", "<u4"),
        ("request_count", "<u8"),
        ("born_pages", "<u8"),
        ("invalidated", "<u8", (max_age_slots,)),
    ])


class TurnoverInvalidationTimeline:
    """An immutable fact timeline; it contains no role or placement labels."""

    def __init__(
        self,
        root: Path,
        *,
        verify_hashes: bool = True,
        manifest_name: str = "manifest.json",
    ) -> None:
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / manifest_name).read_text())
        if (
            self.manifest.get("schema") != TIMELINE_SCHEMA
            or self.manifest.get("status") != "complete"
        ):
            raise ValueError("turnover timeline is unsupported or incomplete")
        self.identity = self.manifest["identity"]
        self.max_age_slots = int(self.identity["max_age_slots"])
        self.dtype = cohort_dtype(self.max_age_slots)
        required = {"catalog.tsv", "cohorts.bin", "slots.tsv", "native_stats.json"}
        if not required <= self.manifest.get("artifacts", {}).keys():
            raise ValueError("turnover timeline lacks required artifacts")
        for item in self.manifest["artifacts"].values():
            path = (self.root / item["path"]).resolve()
            if not path.is_relative_to(self.root) or path.stat().st_size != item["bytes"]:
                raise ValueError("turnover artifact path/size mismatch")
            if verify_hashes:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != item["sha256"]:
                    raise ValueError("turnover artifact hash mismatch")

        self.catalog: list[tuple[str, str]] = []
        with (self.root / "catalog.tsv").open(encoding="utf-8") as stream:
            if stream.readline().rstrip() != "# wasp-uid-profile-catalog-v1":
                raise ValueError("invalid turnover catalog")
            for row in csv.DictReader(stream, delimiter="\t"):
                volume = bytes.fromhex(row["volume_id_hex"]).decode("utf-8")
                self.catalog.extend(
                    (f"{volume}/seg_{index:03d}", volume)
                    for index in range(int(row["segment_count"]))
                )
        if len(self.catalog) != self.manifest["catalog_segments"]:
            raise ValueError("turnover catalog population mismatch")
        if len({segment for segment, _ in self.catalog}) != len(self.catalog):
            raise ValueError("duplicate turnover Segment identity")

        cohort_path = self.root / "cohorts.bin"
        if cohort_path.stat().st_size % self.dtype.itemsize:
            raise ValueError("turnover cohort file is truncated")
        rows = cohort_path.stat().st_size // self.dtype.itemsize
        if rows != self.manifest["cohort_rows"]:
            raise ValueError("turnover cohort row count mismatch")
        self.records = np.memmap(cohort_path, mode="r", dtype=self.dtype, shape=(rows,))
        self.slots = self._read_slots()
        self.complete_slot_count = 0
        for row in self.slots:
            if row["slot"] != self.complete_slot_count or not row["complete"]:
                break
            self.complete_slot_count += 1

    def _read_slots(self) -> tuple[dict[str, int | bool], ...]:
        rows: list[dict[str, int | bool]] = []
        with (self.root / "slots.tsv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                parsed = {key: int(value) for key, value in row.items()}
                parsed["complete"] = bool(parsed["complete"])
                rows.append(parsed)
        if not rows or any(row["slot"] != index for index, row in enumerate(rows)):
            raise ValueError("turnover slot table is not contiguous")
        return tuple(rows)

    def boundary_slot_for_wss(self, wss: float) -> int:
        """Resolve an exact logical-write boundary to its completed slot count."""

        if not np.isfinite(wss) or wss <= 0.0:
            raise ValueError("turnover boundary WSS must be finite and positive")
        numerator = int(self.identity["slot_wss_numerator"])
        denominator = int(self.identity["slot_wss_denominator"])
        if numerator <= 0 or denominator <= 0:
            raise ValueError("turnover timeline has invalid slot WSS identity")
        slots = wss * denominator / numerator
        boundary_slot = round(slots)
        if not np.isclose(slots, boundary_slot) or boundary_slot <= 0:
            raise ValueError("turnover boundary is not aligned to a logical slot")
        if boundary_slot > self.complete_slot_count:
            raise ValueError("turnover boundary exceeds the complete timeline")
        return int(boundary_slot)

    def boundary_timestamp_us(self, boundary_slot: int) -> int:
        """Return the replay timestamp representing one completed logical slot prefix."""

        if type(boundary_slot) is not int or not 0 < boundary_slot <= self.complete_slot_count:
            raise ValueError("turnover boundary slot is outside the complete timeline")
        return int(self.slots[boundary_slot - 1]["last_timestamp_us"]) + 1

    def iter_segment_records(self) -> Iterator[tuple[int, np.ndarray]]:
        """Yield one contiguous read-only record view per observed Segment."""
        if not len(self.records):
            return
        ordinals = self.records["segment_ordinal"]
        boundaries = np.flatnonzero(ordinals[1:] != ordinals[:-1]) + 1
        start = 0
        for end in (*boundaries.tolist(), len(self.records)):
            ordinal = int(ordinals[start])
            if not 0 <= ordinal < len(self.catalog):
                raise ValueError("turnover ordinal outside catalog")
            rows = self.records[start:end]
            births = rows["birth_slot"]
            if len(births) > 1 and np.any(births[1:] <= births[:-1]):
                raise ValueError("turnover Segment cohorts are not strictly ordered")
            yield ordinal, rows
            start = end

    def validate_accounting(self) -> dict[str, int]:
        born = 0
        requests = 0
        observed_segments = 0
        for _, rows in self.iter_segment_records():
            observed_segments += 1
            invalidated = rows["invalidated"].sum(axis=1, dtype=np.uint64)
            if np.any(invalidated > rows["born_pages"]):
                raise ValueError("turnover invalidations exceed cohort births")
            born += int(rows["born_pages"].sum(dtype=np.uint64))
            requests += int(rows["request_count"].sum(dtype=np.uint64))
        return {
            "born_pages": born,
            "request_count": requests,
            "observed_segments": observed_segments,
            "cohort_rows": len(self.records),
        }

