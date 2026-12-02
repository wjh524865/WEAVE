"""Cluster-level migration validation and physical event materialization."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from contextlib import ExitStack
from pathlib import Path
import struct
from typing import Mapping, Sequence

from weave.simulator import LivePageCount, LivePageExtent, SSDEvent, SSDEventWriter, iter_live_page_extents, iter_selected_live_page_extents
from weave.cluster.catalog import CHUNK_SIZE_BLOCKS, GlobalTraceCatalog
from weave.cluster.model import MigrationMove, MigrationPlan
from weave.cluster.state import ClusterState, ClusterStateError


@dataclass(frozen=True)
class MigrationBatchSchedule:
    """An ordered simulation of safe commits, never a published mapping."""

    batches: tuple[MigrationPlan, ...]
    delayed_moves: tuple[MigrationMove, ...]
    delayed_reasons: Mapping[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_count": len(self.batches),
            "planned_moves": sum(len(batch.moves) for batch in self.batches)
                + len(self.delayed_moves),
            "scheduled_moves": sum(len(batch.moves) for batch in self.batches),
            "scheduled_pages": sum(batch.estimated_migration_writes for batch in self.batches),
            "delayed_moves": len(self.delayed_moves),
            "delayed_pages": sum(move.estimated_live_pages for move in self.delayed_moves),
            "delayed_reasons": dict(self.delayed_reasons),
        }


def build_migration_batches(
    state: ClusterState,
    plan: MigrationPlan,
    *,
    live_pages_by_segment: Mapping[str, int],
    execution_limits_by_ssd: Mapping[int, int],
    planned_limits_by_ssd: Mapping[int, int] | None = None,
    enforce_nominal_capacity: bool = True,
) -> MigrationBatchSchedule:
    """Validate declared batches or pack generic units under M-before-D limits.

    The next batch may use space freed by a *completed* previous batch. The
    caller must stop on failure and apply each batch mapping only after its SSD
    barrier succeeds. Cycles without sufficient copying space are deferred.
    Explicit batches are a strict all-or-error contract: never reorder them or
    return a safe subset of a plan whose later decisions depend on departures.
    """

    if set(execution_limits_by_ssd) != set(state.ssd_ids):
        raise ClusterStateError("execution limits must cover every SSD")
    if planned_limits_by_ssd is not None and set(planned_limits_by_ssd) != set(state.ssd_ids):
        raise ClusterStateError("migration receiving limits must cover every SSD")
    for limits in (execution_limits_by_ssd, planned_limits_by_ssd):
        if limits is not None and any(type(value) is not int or value <= 0 for value in limits.values()):
            raise ClusterStateError("migration limits must be positive integer pages")
    if planned_limits_by_ssd is not None and any(
        planned_limits_by_ssd[ssd] > execution_limits_by_ssd[ssd] for ssd in state.ssd_ids
    ):
        raise ClusterStateError("planned capacity P cannot exceed execution capacity E")
    missing = set(state.assignments) - set(live_pages_by_segment)
    if missing:
        raise ClusterStateError(f"missing exact live-page statistics: {sorted(missing)[:5]}")
    live = {ssd_id: 0 for ssd_id in state.ssd_ids}
    nominal = dict(live)
    for segment_id, ssd_id in state.assignments.items():
        pages = live_pages_by_segment[segment_id]
        if not isinstance(pages, int) or pages < 0:
            raise ClusterStateError("live counts must be nonnegative integer pages")
        live[ssd_id] += pages
        nominal[ssd_id] += state.segments[segment_id].allocated_capacity_blocks
    if any(live[ssd] > execution_limits_by_ssd[ssd] for ssd in live):
        raise ClusterStateError("checkpoint live pages already exceed execution capacity")

    units: OrderedDict[str, list[MigrationMove]] = OrderedDict()
    seen: set[str] = set()
    for index, move in enumerate(plan.moves):
        if move.segment_id in seen:
            raise ClusterStateError(f"migration plan repeats Segment {move.segment_id}")
        seen.add(move.segment_id)
        if state.assignments.get(move.segment_id) != move.source_ssd_id:
            raise ClusterStateError(f"migration source does not match {move.segment_id}")
        state.device(move.target_ssd_id)
        if move.estimated_live_pages != live_pages_by_segment[move.segment_id]:
            raise ClusterStateError(f"migration live-page estimate is stale for {move.segment_id}")
        unit_id = str(move.diagnostics.get("atomic_unit_id", f"move-{index}"))
        units.setdefault(unit_id, []).append(move)

    batches: list[MigrationPlan] = []
    pending = list(units.values())
    declared = None
    if plan.execution_batches is not None:
        batch_by_segment = {
            sid: index for index, batch in enumerate(plan.execution_batches) for sid in batch
        }
        declared = [[] for _ in plan.execution_batches]
        for unit in pending:
            indexes = {batch_by_segment[move.segment_id] for move in unit}
            if len(indexes) != 1:
                raise ClusterStateError("an atomic migration unit crosses declared batches")
            declared[indexes.pop()].append(unit)
        pending = declared.pop(0) if declared else []
    reasons: dict[str, str] = {}
    while pending:
        batch_before = dict(live)
        incoming = {ssd: 0 for ssd in live}
        selected: list[MigrationMove] = []
        deferred: list[list[MigrationMove]] = []
        for unit in pending:
            next_live, next_nominal = dict(live), dict(nominal)
            next_incoming = dict(incoming)
            touched: set[int] = set()
            for move in unit:
                pages = live_pages_by_segment[move.segment_id]
                allocated = state.segments[move.segment_id].allocated_capacity_blocks
                source, target = move.source_ssd_id, move.target_ssd_id
                next_live[source] -= pages
                next_live[target] += pages
                next_nominal[source] -= allocated
                next_nominal[target] += allocated
                next_incoming[target] += pages
                touched.update((source, target))
            reason = ""
            for ssd in sorted(touched):
                if batch_before[ssd] + next_incoming[ssd] > execution_limits_by_ssd[ssd]:
                    reason = "migration_peak_overflow"
                    break
                if enforce_nominal_capacity and next_nominal[ssd] > max(state.device(ssd).user_capacity_blocks, nominal[ssd]):
                    reason = "nominal_quota_blocked"
                    break
                if planned_limits_by_ssd is not None:
                    if next_live[ssd] > planned_limits_by_ssd[ssd] and next_live[ssd] >= live[ssd]:
                        reason = "planned_live_capacity_blocked"
                        break
            if reason:
                if declared is not None:
                    raise ClusterStateError(
                        f"explicit migration batch {len(batches)} is unsafe: {reason}; "
                        "refusing to reorder or execute a partial plan"
                    )
                deferred.append(unit)
                reasons.update({move.segment_id: reason for move in unit})
                continue
            selected.extend(unit)
            live, nominal = next_live, next_nominal
            incoming = next_incoming
            for move in unit:
                reasons.pop(move.segment_id, None)
        if not selected:
            break
        batch_diagnostics = dict(plan.diagnostics)
        batch_diagnostics["execution_batch"] = {
            "index": len(batches),
            "live_pages_before": batch_before,
            "incoming_pages": incoming,
            "copy_peak_pages": {ssd: batch_before[ssd] + incoming[ssd] for ssd in live},
            "live_pages_after": dict(live),
        }
        batches.append(replace(plan, moves=tuple(selected), diagnostics=batch_diagnostics,
                               execution_batches=None))
        pending = (declared.pop(0) if declared else []) if declared is not None else deferred
    return MigrationBatchSchedule(
        tuple(batches), tuple(move for unit in pending for move in unit), reasons,
    )


@dataclass(frozen=True)
class MaterializedMigration:
    events_by_ssd: Mapping[int, tuple[SSDEvent, ...]]
    live_pages_by_segment: Mapping[str, int]

    @property
    def migration_write_blocks(self) -> int:
        return sum(self.live_pages_by_segment.values())

    @property
    def invalidated_pages(self) -> int:
        return self.migration_write_blocks


@dataclass(frozen=True)
class MaterializedMigrationFiles:
    event_paths: Mapping[int, tuple[Path, ...]]
    live_pages_by_segment: Mapping[str, int]
    io_metrics: Mapping[str, int]

    @property
    def migration_write_blocks(self) -> int:
        return sum(self.live_pages_by_segment.values())

    @property
    def invalidated_pages(self) -> int:
        return self.migration_write_blocks


def apply_migration_plan(state: ClusterState, plan: MigrationPlan) -> ClusterState:
    """Apply mapping changes after a physical migration barrier succeeds.

    This function deliberately updates only the cluster mapping. The runner
    performs target writes and source invalidations before calling it.
    """

    assignments = dict(state.assignments)
    for move in plan.moves:
        current = assignments.get(move.segment_id)
        if current is None:
            raise ClusterStateError(f"unknown segment {move.segment_id!r}")
        if current != move.source_ssd_id:
            raise ClusterStateError(
                f"{move.segment_id} is on SSD {current}, "
                f"not {move.source_ssd_id}"
            )
        state.device(move.target_ssd_id)
        assignments[move.segment_id] = move.target_ssd_id
    return state.with_assignments(assignments)


def _candidate_extents(
    move: MigrationMove,
    extents: Sequence[LivePageExtent],
    catalog: GlobalTraceCatalog,
) -> tuple[LivePageExtent, ...]:
    selected = []
    for extent in extents:
        layout = catalog.volume(extent.disk_num)
        cursor = extent.lba_4k
        end = extent.lba_4k + extent.length_4k
        while cursor < end:
            chunk_end = min(
                end,
                ((cursor // CHUNK_SIZE_BLOCKS) + 1) * CHUNK_SIZE_BLOCKS,
            )
            segment_index = (
                cursor // CHUNK_SIZE_BLOCKS
            ) % layout.segment_count
            if layout.segment_id(segment_index) == move.segment_id:
                selected.append(LivePageExtent(
                    disk_num=extent.disk_num,
                    lba_4k=cursor,
                    length_4k=chunk_end - cursor,
                ))
            cursor = chunk_end
    return tuple(selected)


def materialize_migration_events(
    state: ClusterState,
    plan: MigrationPlan,
    *,
    live_extents_by_ssd: Mapping[int, Sequence[LivePageExtent]],
    catalog: GlobalTraceCatalog,
) -> MaterializedMigration:
    """Expand cluster moves into target writes and source invalidations.

    The caller must execute every returned SSD batch from immutable input
    checkpoints and publish none of them unless all batches succeed. Mapping
    changes are intentionally separate and happen only after that barrier.
    """

    seen_segments: set[str] = set()
    migration_events: dict[int, list[SSDEvent]] = {
        ssd_id: [] for ssd_id in state.ssd_ids
    }
    invalidation_events: dict[int, list[SSDEvent]] = {
        ssd_id: [] for ssd_id in state.ssd_ids
    }
    live_counts: dict[str, int] = {}
    for move in plan.moves:
        if move.segment_id in seen_segments:
            raise ClusterStateError(
                f"migration plan repeats Segment {move.segment_id}"
            )
        seen_segments.add(move.segment_id)
        current = state.assignments.get(move.segment_id)
        if current != move.source_ssd_id:
            raise ClusterStateError(
                f"{move.segment_id} is on SSD {current}, "
                f"not {move.source_ssd_id}"
            )
        state.device(move.target_ssd_id)
        source_extents = live_extents_by_ssd.get(move.source_ssd_id)
        if source_extents is None:
            raise ClusterStateError(
                f"missing live-page index for SSD {move.source_ssd_id}"
            )
        extents = _candidate_extents(move, source_extents, catalog)
        live_counts[move.segment_id] = sum(
            extent.length_4k for extent in extents
        )
        for extent in extents:
            migration_events[move.target_ssd_id].append(SSDEvent(
                "M", extent.disk_num, extent.lba_4k, extent.length_4k
            ))
            invalidation_events[move.source_ssd_id].append(SSDEvent(
                "D", extent.disk_num, extent.lba_4k, extent.length_4k
            ))

    events_by_ssd = {
        ssd_id: tuple(migration_events[ssd_id] + invalidation_events[ssd_id])
        for ssd_id in state.ssd_ids
        if migration_events[ssd_id] or invalidation_events[ssd_id]
    }
    return MaterializedMigration(
        events_by_ssd=events_by_ssd,
        live_pages_by_segment=live_counts,
    )


_MIGRATION_EXTENT = struct.Struct("<IQQ")


def materialize_migration_event_files(
    state: ClusterState,
    plan: MigrationPlan,
    *,
    selected_extent_paths_by_ssd: Mapping[int, Path],
    output_directory: Path,
    selection_segment_ids: Sequence[str] | None = None,
) -> MaterializedMigrationFiles:
    """Materialize selected extents with one spool read and M-before-D files.

    ``selection_segment_ids`` identifies move indexes in a selection produced
    for a larger migration round.  This allows many physical batches to reuse
    one checkpoint scan while each batch still emits only its own M/D events.
    """

    move_by_segment: dict[str, tuple[int, MigrationMove]] = {}
    if selection_segment_ids is None:
        selection_segment_ids = tuple(move.segment_id for move in plan.moves)
    else:
        selection_segment_ids = tuple(selection_segment_ids)
    if len(set(selection_segment_ids)) != len(selection_segment_ids):
        raise ClusterStateError("migration selection repeats a Segment")
    selection_index = {
        segment_id: index for index, segment_id in enumerate(selection_segment_ids)
    }
    moves_by_source: dict[int, set[int]] = {}
    for move_index, move in enumerate(plan.moves):
        if move.segment_id in move_by_segment:
            raise ClusterStateError(
                f"migration plan repeats Segment {move.segment_id}"
            )
        if state.assignments.get(move.segment_id) != move.source_ssd_id:
            raise ClusterStateError(
                f"{move.segment_id} is on SSD "
                f"{state.assignments.get(move.segment_id)}, not {move.source_ssd_id}"
            )
        state.device(move.target_ssd_id)
        move_by_segment[move.segment_id] = (move_index, move)
        try:
            selected_index = selection_index[move.segment_id]
        except KeyError as exc:
            raise ClusterStateError(
                f"migration selection omits Segment {move.segment_id}"
            ) from exc
        moves_by_source.setdefault(move.source_ssd_id, set()).add(selected_index)

    spool_paths = {
        index: output_directory / f"move-{index:06d}.extents"
        for index in range(len(plan.moves))
    }
    handles: OrderedDict[int, object] = OrderedDict()
    live_counts = {move.segment_id: 0 for move in plan.moves}
    selected_extent_records = 0

    def spool_handle(move_index: int):
        handle = handles.pop(move_index, None)
        if handle is None:
            if len(handles) >= 64:
                _old_index, old_handle = handles.popitem(last=False)
                old_handle.close()
            handle = spool_paths[move_index].open("ab")
        handles[move_index] = handle
        return handle

    try:
        try:
            for source_ssd, move_indexes in sorted(moves_by_source.items()):
                source_path = selected_extent_paths_by_ssd.get(source_ssd)
                if source_path is None:
                    raise ClusterStateError(
                        f"missing selected live-page index for SSD {source_ssd}"
                    )
                for extent in iter_selected_live_page_extents(source_path):
                    if extent.move_index not in move_indexes:
                        # The source selection may contain another physical
                        # batch from the same migration round.
                        continue
                    if extent.move_index >= len(selection_segment_ids):
                        raise ClusterStateError(
                            "selected live-page index exceeds its selection plan"
                        )
                    segment_id = selection_segment_ids[extent.move_index]
                    try:
                        local_index, move = move_by_segment[segment_id]
                    except KeyError as exc:
                        raise ClusterStateError(
                            "selected live-page index refers to an unplanned Segment"
                        ) from exc
                    if move.source_ssd_id != source_ssd:
                        raise ClusterStateError(
                            "selected live-page index assigns a Segment to the wrong source SSD"
                        )
                    spool_handle(local_index).write(
                        _MIGRATION_EXTENT.pack(
                            extent.disk_num,
                            extent.lba_4k,
                            extent.length_4k,
                        )
                    )
                    live_counts[segment_id] += extent.length_4k
                    selected_extent_records += 1
        finally:
            for handle in handles.values():
                handle.close()
            handles.clear()

        target_paths = {
            ssd_id: output_directory / f"ssd-{ssd_id:04d}.migration-M.events"
            for ssd_id in sorted({move.target_ssd_id for move in plan.moves})
        }
        source_paths = {
            ssd_id: output_directory / f"ssd-{ssd_id:04d}.migration-D.events"
            for ssd_id in sorted({move.source_ssd_id for move in plan.moves})
        }
        with ExitStack() as stack:
            target_writers = {
                ssd_id: stack.enter_context(SSDEventWriter(path))
                for ssd_id, path in target_paths.items()
            }
            source_writers = {
                ssd_id: stack.enter_context(SSDEventWriter(path))
                for ssd_id, path in source_paths.items()
            }
            for move_index, move in enumerate(plan.moves):
                if not spool_paths[move_index].is_file():
                    continue
                with spool_paths[move_index].open("rb") as handle:
                    while True:
                        payload = handle.read(_MIGRATION_EXTENT.size)
                        if not payload:
                            break
                        if len(payload) != _MIGRATION_EXTENT.size:
                            raise ClusterStateError(
                                "migration extent spool is truncated"
                            )
                        disk_num, lba_4k, length_4k = (
                            _MIGRATION_EXTENT.unpack(payload)
                        )
                        target_writers[move.target_ssd_id].append(SSDEvent(
                            "M", disk_num, lba_4k, length_4k
                        ))
                        source_writers[move.source_ssd_id].append(SSDEvent(
                            "D", disk_num, lba_4k, length_4k
                        ))
        endpoints = sorted(set(target_paths) | set(source_paths))
        event_paths = {
            ssd_id: tuple(
                path
                for path in (
                    target_paths.get(ssd_id),
                    source_paths.get(ssd_id),
                )
                if path is not None
            )
            for ssd_id in endpoints
        }
        selected_extent_read_bytes = sum(
            selected_extent_paths_by_ssd[source].stat().st_size
            for source in moves_by_source
        )
        spool_bytes = sum(
            path.stat().st_size
            for path in spool_paths.values()
            if path.is_file()
        )
        migration_event_write_bytes = sum(
            path.stat().st_size
            for paths in event_paths.values()
            for path in paths
        )
        return MaterializedMigrationFiles(
            event_paths,
            live_counts,
            {
                "source_ssds": len(moves_by_source),
                "endpoint_ssds": len(endpoints),
                "selected_extent_records": selected_extent_records,
                "selected_extent_read_bytes": selected_extent_read_bytes,
                "spool_write_bytes": spool_bytes,
                "spool_read_bytes": spool_bytes,
                "migration_event_write_bytes": migration_event_write_bytes,
            },
        )
    finally:
        for path in spool_paths.values():
            path.unlink(missing_ok=True)


def count_live_pages_by_segment(
    state: ClusterState,
    *,
    live_extents_by_ssd: Mapping[int, Sequence[LivePageExtent]],
    catalog: GlobalTraceCatalog,
) -> dict[str, int]:
    """Count checkpoint live pages per Segment before migration planning."""

    if set(live_extents_by_ssd) != set(state.ssd_ids):
        raise ClusterStateError("live-page indexes must cover every SSD")
    counts = {segment_id: 0 for segment_id in state.segments}
    for ssd_id, extents in live_extents_by_ssd.items():
        state.device(ssd_id)
        for extent in extents:
            layout = catalog.volume(extent.disk_num)
            cursor = extent.lba_4k
            end = extent.lba_4k + extent.length_4k
            while cursor < end:
                chunk_end = min(
                    end,
                    ((cursor // CHUNK_SIZE_BLOCKS) + 1) * CHUNK_SIZE_BLOCKS,
                )
                segment_index = (
                    cursor // CHUNK_SIZE_BLOCKS
                ) % layout.segment_count
                segment_id = layout.segment_id(segment_index)
                if segment_id not in counts:
                    raise ClusterStateError(
                        f"live-page index references unknown Segment {segment_id}"
                    )
                if state.assignments.get(segment_id) != ssd_id:
                    raise ClusterStateError(
                        f"live Segment {segment_id} is on SSD {ssd_id}, but the "
                        f"cluster mapping says SSD {state.assignments.get(segment_id)}"
                    )
                counts[segment_id] += chunk_end - cursor
                cursor = chunk_end
    return counts


def count_native_live_pages_by_segment(
    state: ClusterState,
    *,
    live_counts_by_ssd: Mapping[int, Sequence[LivePageCount]],
    catalog: GlobalTraceCatalog,
) -> dict[str, int]:
    """Validate and map compact native checkpoint counts to Segment IDs."""

    if set(live_counts_by_ssd) != set(state.ssd_ids):
        raise ClusterStateError("native live-page counts must cover every SSD")
    counts = {segment_id: 0 for segment_id in state.segments}
    observed: set[str] = set()
    for ssd_id, rows in live_counts_by_ssd.items():
        state.device(ssd_id)
        for row in rows:
            layout = catalog.volume(row.compact_volume_id)
            segment_id = layout.segment_id(row.segment_index)
            if segment_id not in counts:
                raise ClusterStateError(
                    f"live-page counts reference unknown Segment {segment_id}"
                )
            if segment_id in observed:
                raise ClusterStateError(
                    f"live-page counts repeat Segment {segment_id}"
                )
            observed.add(segment_id)
            assigned_ssd = state.assignments.get(segment_id)
            if assigned_ssd != ssd_id:
                raise ClusterStateError(
                    f"live Segment {segment_id} is on SSD {ssd_id}, but the "
                    f"cluster mapping says SSD {assigned_ssd}"
                )
            counts[segment_id] = row.live_pages
    return counts


__all__ = [
    "MigrationBatchSchedule",
    "build_migration_batches",
    "MaterializedMigration",
    "MaterializedMigrationFiles",
    "apply_migration_plan",
    "count_live_pages_by_segment",
    "count_native_live_pages_by_segment",
    "materialize_migration_events",
    "materialize_migration_event_files",
]
