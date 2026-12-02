"""Validate complete-Segment selection and describe the native bitmap geometry."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

from weave.trace.catalog import segments_for_capacity_gb
from weave.trace.global_trace.format import GlobalTraceBuildError


def write_frozen_segment_selection(
    path: Path, source: Mapping[str, object], segments: Mapping[int, Sequence[int]],
    *, segment_size_gb: int,
) -> dict:
    if type(segment_size_gb) is not int or segment_size_gb <= 0 or not segments:
        raise GlobalTraceBuildError("Segment selection and positive segment_size_gb are required")
    volumes = {item["compact_volume_id"]: item for item in source["volumes"]}
    rows = []
    for compact_id, indices in segments.items():
        if type(compact_id) is not int or compact_id not in volumes:
            raise GlobalTraceBuildError("Segment selection references an unknown Volume")
        if not indices or any(type(index) is not int for index in indices):
            raise GlobalTraceBuildError("selected Segment indices must be nonempty integers")
        count = segments_for_capacity_gb(volumes[compact_id]["disk_size_gb"], segment_size_gb)
        if len(set(indices)) != len(indices) or any(not 0 <= index < count for index in indices):
            raise GlobalTraceBuildError("duplicate or out-of-range selected Segment")
        pages = volumes[compact_id]["disk_size_gb"] * 262144
        rows.extend((compact_id, count, index, pages) for index in indices)
    rows.sort()
    content = "# wasp-global-segment-selection-v1\ncompact_volume_id\tsegment_count\tsegment_index\ttotal_pages\n"
    content += "".join("\t".join(map(str, row)) + "\n" for row in rows)
    path.write_text(content, encoding="ascii")
    return {
        "schema": "wasp-global-segment-selection-v1",
        "segment_size_gb": segment_size_gb,
        "routing": "(lba_sectors // 2048) % volume_segment_count",
        "selected_segment_count": len(rows),
        "table_sha256": hashlib.sha256(content.encode("ascii")).hexdigest(),
        "segments": [[row[0], row[2]] for row in rows],
    }
