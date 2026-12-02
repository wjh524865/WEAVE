#!/usr/bin/env python3
"""Validated trace-WSS prefill plans for the 4 KiB simulator.

Feature extraction writes one sorted extent sidecar per temp segment.  This
module turns a set of those sidecars into one deterministic, streaming prefill
phase while sharing the exact same disk-id registry with the measurement
stream.
"""
from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from weave.features.prefill import PREFILL_HEADER_PREFIX, PrefillIndexHeader, iter_prefill_extents, read_prefill_index_header
from weave.features.profile import NORMALIZER, PROFILE_SCHEMA, SegmentProfile, load_profile_yaml
from weave.trace.sources import LOGICAL_BLOCK_SIZE_BYTES, LOGICAL_CHUNK_SIZE_BLOCKS, TempFileSource
from weave.simulator.address import StableDiskIdMap


TRACE_WSS_PREFILL_SCHEMA = "trace-wss-sorted-v1"


@dataclass(frozen=True)
class _PrefillMember:
    temp_path: Path
    index_path: Path
    unique_vbas: int
    extent_count: int
    disk_id: str | None
    numeric_disk_id: int | None


@dataclass(frozen=True)
class PreparedReplaySource:
    """Validated immutable metadata needed to launch one replay source."""

    temp_path: Path
    index_path: Path
    unique_vbas: int
    extent_count: int
    disk_id: str | None
    analysis_time_start: str
    analysis_time_end: str


@dataclass(frozen=True)
class TraceWssPrefillPlan:
    """A deterministic prefill plan built from extracted extent sidecars."""

    members: tuple[_PrefillMember, ...]
    total_unique_vbas: int

    def iter_records(self) -> Iterator[tuple[str, int]]:
        """Yield numeric extents for diagnostics and tests."""
        counted = 0
        for numeric_disk_id, start_lba, length in _iter_union_extents(
            self.members
        ):
            counted += length
            yield f"{numeric_disk_id} {start_lba} {length}\n", length
        if counted != self.total_unique_vbas:
            raise ValueError(
                "prefill sidecars overlap across segments: "
                f"profile sum={self.total_unique_vbas}, union={counted}"
            )


def _profiles_for_sources(
    sources: Sequence[TempFileSource],
    overrides: Mapping[str, SegmentProfile] | None,
) -> tuple[SegmentProfile, ...]:
    """Resolve profiles once per volume instead of once per segment."""

    volume_cache: dict[Path, Mapping[str, SegmentProfile]] = {}
    profiles: list[SegmentProfile] = []
    for source in sources:
        temp_path = source.temp_path.resolve()
        profile = (
            overrides.get(str(temp_path))
            if overrides is not None else None
        )
        if profile is None:
            profile_path = temp_path.parent / "profile.yaml"
            cached = volume_cache.get(profile_path)
            if cached is None:
                cached = load_profile_yaml(profile_path)
                volume_cache[profile_path] = cached
            segment_id = temp_path.stem.replace("seg_", "")
            profile = cached.get(segment_id)
        if profile is None:
            raise ValueError(f"profile missing for prefill source: {temp_path}")
        profiles.append(profile)
    return tuple(profiles)


def _resolve_local_sidecar(temp_path: Path, relative_name: str) -> Path:
    if not relative_name:
        raise ValueError(f"profile has no prefill sidecar: {temp_path}")
    parent = temp_path.parent.resolve()
    candidate = (parent / relative_name).resolve()
    try:
        candidate.relative_to(parent)
    except ValueError as exc:
        raise ValueError(
            f"prefill sidecar must remain beside its temp file: {relative_name}"
        ) from exc
    if not candidate.is_file():
        raise ValueError(f"prefill sidecar does not exist: {candidate}")
    return candidate


def _validate_profile(
    source: TempFileSource,
    profile: SegmentProfile,
    *,
    expected_time_start: str,
    expected_time_end: str,
    validate_source_contract: bool = True,
) -> Path:
    if validate_source_contract:
        block_size, chunk_size = source.format_contract()
        if (
            block_size != LOGICAL_BLOCK_SIZE_BYTES
            or chunk_size != LOGICAL_CHUNK_SIZE_BLOCKS
        ):
            raise ValueError(
                f"trace-WSS prefill requires a 4 KiB temp: {source.temp_path}"
            )
    if (
        profile.profile_schema_version != PROFILE_SCHEMA
        or profile.normalizer_version != NORMALIZER
        or profile.block_size_bytes != LOGICAL_BLOCK_SIZE_BYTES
        or profile.chunk_size_blocks != LOGICAL_CHUNK_SIZE_BLOCKS
    ):
        raise ValueError(
            f"trace-WSS prefill requires a canonical profile: "
            f"{source.temp_path}"
        )
    if (
        profile.analysis_time_start != expected_time_start
        or profile.analysis_time_end != expected_time_end
    ):
        raise ValueError(
            "prefill profile window does not match measurement window: "
            f"{source.temp_path}"
        )
    if profile.unique_vbas_est < 0 or profile.prefill_extent_count < 0:
        raise ValueError(f"negative prefill count in profile: {source.temp_path}")
    return _resolve_local_sidecar(
        source.temp_path.resolve(),
        profile.prefill_index_file,
    )


def _single_disk(index_path: Path, unique_vbas: int) -> str | None:
    disk_id = _first_extent_disk(index_path, unique_vbas)
    if unique_vbas > 0 and disk_id is None:
        raise ValueError(f"non-empty prefill sidecar has no disk: {index_path}")
    last_disk_id = _last_extent_disk(index_path)
    if last_disk_id != disk_id:
        # validate_prefill_index already proved global disk/LBA ordering, so
        # equal first/last disk ids are sufficient to establish single-disk.
        raise ValueError(
            "each segment prefill sidecar must contain exactly one disk: "
            f"{index_path}"
        )
    return disk_id


def _first_extent_disk(
    index_path: Path,
    unique_vbas: int,
) -> str | None:
    """Read the disk id with one small sequential sidecar read."""

    if unique_vbas == 0:
        return None
    with open(index_path, "r", encoding="utf-8") as handle:
        header = handle.readline()
        if not header.startswith(PREFILL_HEADER_PREFIX):
            raise ValueError(f"invalid prefill header in {index_path}")
        raw_line = handle.readline()
    try:
        payload = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid first prefill extent: {index_path}"
        ) from exc
    if (
        not isinstance(payload, list)
        or len(payload) != 3
        or not isinstance(payload[0], str)
    ):
        raise ValueError(f"invalid first prefill extent: {index_path}")
    return payload[0]


def _last_extent_disk(index_path: Path) -> str | None:
    """Read only the final JSONL body record (without rescanning the file)."""
    with open(index_path, "rb") as handle:
        handle.seek(0, 2)
        cursor = handle.tell()
        while cursor:
            cursor -= 1
            handle.seek(cursor)
            if handle.read(1) not in (b"\n", b"\r"):
                break
        if cursor == 0:
            return None
        end = cursor + 1
        while cursor:
            cursor -= 1
            handle.seek(cursor)
            if handle.read(1) == b"\n":
                cursor += 1
                break
        handle.seek(cursor)
        raw_line = handle.read(end - cursor)
    try:
        payload = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid final prefill extent: {index_path}") from exc
    if (
        not isinstance(payload, list)
        or len(payload) != 3
        or not isinstance(payload[0], str)
    ):
        raise ValueError(f"invalid final prefill extent: {index_path}")
    return payload[0]


def prepare_replay_source(
    source: TempFileSource,
    profile: SegmentProfile,
    *,
    expected_time_start: str,
    expected_time_end: str,
    validated_format_contract: tuple[int, int] | None = None,
    defer_sidecar_validation_to_cpp: bool = False,
) -> PreparedReplaySource:
    """Validate one immutable temp/profile/sidecar tuple exactly once."""

    if not isinstance(source, TempFileSource):
        raise TypeError("replay preparation requires TempFileSource")
    if not isinstance(profile, SegmentProfile):
        raise TypeError("replay preparation requires SegmentProfile")
    if validated_format_contract is None:
        source.format_contract()
    elif validated_format_contract != (
        LOGICAL_BLOCK_SIZE_BYTES,
        LOGICAL_CHUNK_SIZE_BLOCKS,
    ):
        raise ValueError(
            "validated temp contract is not canonical 4 KiB/1 MiB"
        )
    index_path = _validate_profile(
        source,
        profile,
        expected_time_start=expected_time_start,
        expected_time_end=expected_time_end,
        validate_source_contract=False,
    )
    if defer_sidecar_validation_to_cpp:
        unique_vbas = profile.unique_vbas_est
        extent_count = profile.prefill_extent_count
        disk_id = _first_extent_disk(index_path, unique_vbas)
    else:
        header = _trusted_prefill_header(
            index_path,
            profile,
            expected_time_start=expected_time_start,
            expected_time_end=expected_time_end,
        )
        unique_vbas = header.unique_vbas
        extent_count = header.extent_count
        disk_id = _single_disk(index_path, unique_vbas)
    return PreparedReplaySource(
        temp_path=source.temp_path.resolve(),
        index_path=index_path,
        unique_vbas=unique_vbas,
        extent_count=extent_count,
        disk_id=disk_id,
        analysis_time_start=expected_time_start,
        analysis_time_end=expected_time_end,
    )


def prepare_replay_sources(
    sources: Sequence[TempFileSource],
    *,
    expected_time_start: str,
    expected_time_end: str,
    profile_overrides: Mapping[str, SegmentProfile] | None = None,
    defer_sidecar_validation_to_cpp: bool = False,
) -> tuple[PreparedReplaySource, ...]:
    """Resolve volume profiles once and prepare every replay source."""

    profiles = _profiles_for_sources(sources, profile_overrides)
    return tuple(
        prepare_replay_source(
            source,
            profile,
            expected_time_start=expected_time_start,
            expected_time_end=expected_time_end,
            defer_sidecar_validation_to_cpp=(
                defer_sidecar_validation_to_cpp
            ),
        )
        for source, profile in zip(sources, profiles)
    )


def _member_extent_iterator(
    member: _PrefillMember,
) -> Iterator[tuple[int, int, int]]:
    if member.disk_id is None or member.numeric_disk_id is None:
        return
    for extent in iter_prefill_extents(member.index_path):
        if extent.disk_id != member.disk_id:
            raise ValueError(
                "each segment prefill sidecar must contain exactly one disk: "
                f"{member.index_path}"
            )
        yield member.numeric_disk_id, extent.start_lba, extent.length


def _iter_union_extents(
    members: Sequence[_PrefillMember],
) -> Iterator[tuple[int, int, int]]:
    heap: list[
        tuple[
            int,
            int,
            int,
            int,
            Iterator[tuple[int, int, int]],
        ]
    ] = []
    for serial, member in enumerate(members):
        iterator = iter(_member_extent_iterator(member))
        try:
            disk_id, start_lba, length = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(
            heap,
            (disk_id, start_lba, serial, length, iterator),
        )

    current_disk: int | None = None
    current_start = 0
    current_end = 0
    while heap:
        disk_id, start_lba, serial, length, iterator = heapq.heappop(heap)
        end_lba = start_lba + length
        if current_disk is None:
            current_disk = disk_id
            current_start = start_lba
            current_end = end_lba
        elif disk_id == current_disk and start_lba <= current_end:
            # Adjacent extents coalesce; overlap is tolerated here so the
            # aggregate-count check can turn it into an explicit contract
            # failure instead of emitting duplicate warmup writes.
            current_end = max(current_end, end_lba)
        else:
            yield current_disk, current_start, current_end - current_start
            current_disk = disk_id
            current_start = start_lba
            current_end = end_lba

        try:
            next_disk, next_start, next_length = next(iterator)
        except StopIteration:
            continue
        heapq.heappush(
            heap,
            (next_disk, next_start, serial, next_length, iterator),
        )

    if current_disk is not None:
        yield current_disk, current_start, current_end - current_start


def _trusted_prefill_header(
    index_path: Path,
    profile: SegmentProfile,
    *,
    expected_time_start: str,
    expected_time_end: str,
) -> PrefillIndexHeader:
    """Check cheap header/profile compatibility without rescanning an index.

    The mix fast path treats extracted temp/profile/sidecar files as immutable.
    ``iter_records()`` still validates each emitted extent before it reaches
    the measurement marker; this helper only skips duplicate SHA and full
    preflight scans that are useful for cache/audit paths.
    """
    header = read_prefill_index_header(index_path)
    expected_fields = (
        ("analysis_stream_sha256", profile.analysis_stream_sha256,
         header.analysis_stream_sha256),
        ("unique_vbas", profile.unique_vbas_est, header.unique_vbas),
        ("extent_count", profile.prefill_extent_count, header.extent_count),
        ("block_size_bytes", LOGICAL_BLOCK_SIZE_BYTES,
         header.block_size_bytes),
        ("window_size_seconds", profile.window_size_seconds,
         header.window_size_seconds),
        ("analysis_time_start", expected_time_start,
         header.analysis_time_start),
        ("analysis_time_end", expected_time_end,
         header.analysis_time_end),
    )
    for name, expected, actual in expected_fields:
        if expected != actual:
            raise ValueError(
                f"prefill {name} mismatch: expected {expected!r}, "
                f"got {actual!r}"
            )
    return header


def build_trace_wss_prefill_plan(
    sources: Sequence[TempFileSource],
    *,
    disk_id_map: StableDiskIdMap,
    expected_time_start: str,
    expected_time_end: str,
    profile_overrides: Mapping[str, SegmentProfile] | None = None,
) -> TraceWssPrefillPlan:
    """Load trusted sidecar headers and construct the prefill plan.

    The caller owns artifact immutability. This path checks only schema,
    geometry, time-window, and count compatibility; it deliberately avoids
    whole-file hashing before every simulation.
    """
    if not isinstance(disk_id_map, StableDiskIdMap):
        raise TypeError(
            "disk_id_map must be one shared StableDiskIdMap instance"
        )
    if not sources:
        raise ValueError("trace-WSS prefill requires at least one temp source")

    prepared = prepare_replay_sources(
        sources,
        expected_time_start=expected_time_start,
        expected_time_end=expected_time_end,
        profile_overrides=profile_overrides,
    )
    return build_prepared_trace_wss_prefill_plan(
        prepared,
        disk_id_map=disk_id_map,
        expected_time_start=expected_time_start,
        expected_time_end=expected_time_end,
    )


def build_prepared_trace_wss_prefill_plan(
    sources: Sequence[PreparedReplaySource],
    *,
    disk_id_map: StableDiskIdMap,
    expected_time_start: str,
    expected_time_end: str,
) -> TraceWssPrefillPlan:
    """Build a replay plan without reopening already validated artifacts."""

    if not isinstance(disk_id_map, StableDiskIdMap):
        raise TypeError(
            "disk_id_map must be one shared StableDiskIdMap instance"
        )
    if not sources:
        raise ValueError("trace-WSS prefill requires at least one source")
    members: list[_PrefillMember] = []
    for source in sources:
        if not isinstance(source, PreparedReplaySource):
            raise TypeError(
                "prepared replay plan requires PreparedReplaySource"
            )
        if (
            source.analysis_time_start != expected_time_start
            or source.analysis_time_end != expected_time_end
        ):
            raise ValueError(
                "prepared replay source window does not match measurement "
                f"window: {source.temp_path}"
            )
        if source.unique_vbas < 0 or source.extent_count < 0:
            raise ValueError(
                f"prepared replay source has negative counts: "
                f"{source.temp_path}"
            )
        if (source.disk_id is None) != (
            source.unique_vbas == 0 and source.extent_count == 0
        ):
            raise ValueError(
                f"prepared replay source disk/count mismatch: "
                f"{source.temp_path}"
            )
        numeric_disk_id = (
            disk_id_map.get_or_assign(source.disk_id)
            if source.disk_id is not None else None
        )
        members.append(
            _PrefillMember(
                temp_path=source.temp_path,
                index_path=source.index_path,
                unique_vbas=source.unique_vbas,
                extent_count=source.extent_count,
                disk_id=source.disk_id,
                numeric_disk_id=numeric_disk_id,
            )
        )

    expected_unique_vbas = sum(member.unique_vbas for member in members)
    return TraceWssPrefillPlan(
        members=tuple(members),
        total_unique_vbas=expected_unique_vbas,
    )


def iter_trace_wss_prefill_records(
    sources: Sequence[TempFileSource],
    *,
    disk_id_map: StableDiskIdMap,
    expected_time_start: str,
    expected_time_end: str,
    profile_overrides: Mapping[str, SegmentProfile] | None = None,
) -> Iterator[tuple[str, int]]:
    """Convenience wrapper around :func:`build_trace_wss_prefill_plan`."""
    plan = build_trace_wss_prefill_plan(
        sources,
        disk_id_map=disk_id_map,
        expected_time_start=expected_time_start,
        expected_time_end=expected_time_end,
        profile_overrides=profile_overrides,
    )
    return plan.iter_records()
