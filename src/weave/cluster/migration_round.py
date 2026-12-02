"""Merge physically completed batches from one frozen plan into epoch accounting."""
from __future__ import annotations

from typing import Sequence

from weave.cluster.epoch import merge_phase_metrics, merge_timing_metrics


_SCHEDULER_MAX_FIELDS = frozenset({
    "configured_max_workers", "mem_available_bytes_at_barrier_start",
    "host_memory_reserve_bytes", "effective_worker_memory_budget_bytes",
    "min_free_bytes", "peak_active_workers", "peak_estimated_worker_memory_bytes",
    "worker_memory_estimate_min_bytes", "worker_memory_estimate_p50_bytes",
    "worker_memory_estimate_p95_bytes", "worker_memory_estimate_max_bytes",
})


def merge_migration_outputs(outputs: Sequence[tuple]) -> tuple:
    """Sum copied/invalidated/GC work but retain concurrency and memory peaks."""
    scheduler: dict[str, int | float] = {}
    for output in outputs:
        for key, value in output[6].items():
            if key == "selected_to_scanned_ratio":
                continue
            if key in _SCHEDULER_MAX_FIELDS:
                scheduler[key] = max(scheduler.get(key, 0), value)
            else:
                scheduler[key] = scheduler.get(key, 0) + value
    scheduler["barriers"] = len(outputs)
    scanned = scheduler.get("metadata_entries_scanned", 0)
    scheduler["selected_to_scanned_ratio"] = (
        scheduler.get("selected_live_pages", 0) / scanned if scanned else 0.0
    )
    return (
        sum(row[0] for row in outputs), sum(row[1] for row in outputs),
        merge_phase_metrics([row[2] for row in outputs]),
        merge_timing_metrics([row[3] for row in outputs]),
        sum(row[4] for row in outputs), sum(row[5] for row in outputs), scheduler,
    )


__all__ = ["merge_migration_outputs"]
