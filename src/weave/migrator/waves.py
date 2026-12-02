"""Capacity-safe component copy waves and independent prefix validation."""
from __future__ import annotations

from time import perf_counter

import numpy as np

from weave.migrator.model import solver_time_left


def _closed_wave(remaining, origin, target, live, current, planned, soft, deadline, diagnostics, time_limit):
    """A stalled serial choice may still admit an atomic exchange wave."""
    from weave.cluster.policies.migration.optimization_backend import Bounds, LinearConstraint, coo_matrix, milp

    started = perf_counter()
    n, disks = len(remaining), len(planned)
    source, destination = origin[remaining], target[remaining]
    columns = np.arange(n)
    scale = max(float(live[remaining].mean()), 1.)
    pages = live[remaining] / scale
    matrix = coo_matrix((np.concatenate((pages, pages, -pages, np.ones(n))),
        (np.concatenate((destination, disks + destination, disks + source, np.full(n, 2 * disks))),
         np.tile(columns, 4))), shape=(2 * disks + 1, n)).tocsr()
    lower = np.full(2 * disks + 1, -np.inf); lower[-1] = 1
    upper = np.concatenate(((soft - current) / scale, (planned - current) / scale, [np.inf]))
    solved = milp(-pages, integrality=np.ones(n), bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": solver_time_left(time_limit, deadline), "mip_rel_gap": .05})
    diagnostics.append({"status": solved.message, "seconds": perf_counter() - started,
                        "variables": n, "kind": "closed_wave"})
    if solved.x is None:
        return []
    selected = remaining[solved.x >= .5]
    incoming = np.bincount(target[selected], weights=live[selected], minlength=disks).astype(np.int64)
    outgoing = np.bincount(origin[selected], weights=live[selected], minlength=disks).astype(np.int64)
    if (not len(selected) or np.any(current + incoming > soft)
            or np.any(current + incoming - outgoing > planned)
            or np.any(current + incoming - outgoing < 0)):
        return []
    return selected.tolist()


def plan_copy_waves(*, origin, target, live, planned, execution, peak_fraction, deadline=None,
                    diagnostics=None, solver_time_limit_seconds=20.):
    """Release pressured sources first; only previous waves supply copy space."""
    if not np.isfinite(peak_fraction) or not 0 < peak_fraction <= 1:
        raise ValueError("copy peak fraction must be in (0, 1]")
    count = len(planned)
    remaining = np.flatnonzero(origin != target)
    current = np.bincount(origin, weights=live, minlength=count).astype(np.int64)
    soft = np.floor(execution * peak_fraction).astype(np.int64)
    if np.any(current > soft):
        raise ValueError("soft cap is below the starting live occupancy")
    batches = []
    diagnostics = [] if diagnostics is None else diagnostics
    while len(remaining):
        solver_time_left(1, deadline)
        before = current.copy()
        incoming = np.zeros(count, dtype=np.int64)
        pending_in = np.bincount(target[remaining], weights=live[remaining], minlength=count)
        pressure = pending_in / np.maximum(soft - current, 1)
        # Large pressured source first, then a destination with ample slack.
        ordered = sorted(remaining.tolist(), key=lambda row: (
            -pressure[origin[row]], -(soft[target[row]] - current[target[row]]),
            int(live[row]), row))
        selected, deferred = [], []
        for position, row in enumerate(ordered):
            if position % 1024 == 0:
                solver_time_left(1, deadline)
            source, destination, pages = int(origin[row]), int(target[row]), int(live[row])
            if before[destination] + incoming[destination] + pages > soft[destination]:
                deferred.append(row); continue
            after_destination = current[destination] + pages
            if after_destination > planned[destination] and after_destination >= current[destination]:
                deferred.append(row); continue
            selected.append(row)
            incoming[destination] += pages
            current[source] -= pages
            current[destination] += pages
        if not selected:
            selected = _closed_wave(remaining, origin, target, live, current, planned, soft, deadline,
                                    diagnostics, solver_time_limit_seconds)
            if not selected:
                return batches, remaining.tolist()
            chosen = np.asarray(selected)
            current += (np.bincount(target[chosen], weights=live[chosen], minlength=count).astype(np.int64)
                        - np.bincount(origin[chosen], weights=live[chosen], minlength=count).astype(np.int64))
            deferred = remaining[~np.isin(remaining, chosen)].tolist()
        batches.append(selected)
        remaining = np.asarray(deferred, dtype=np.int64)
    return batches, []


def validate_copy_waves(*, batches, origin, target, live, execution, planned, copy_peak_fraction=1.0):
    """Independently reconcile each declared copy peak, commit and final map."""
    started = perf_counter()
    if not np.isfinite(copy_peak_fraction) or not 0 < copy_peak_fraction <= 1:
        raise ValueError("copy peak fraction must be in (0, 1]")
    count = len(execution)
    soft = np.floor(execution * copy_peak_fraction).astype(np.int64)
    current = np.bincount(origin, weights=live, minlength=count).astype(np.int64)
    realized = origin.copy()
    seen, waves, all_peaks = set(), [], []
    for index, batch in enumerate(batches):
        rows = np.asarray(batch, dtype=np.int64)
        if not len(rows) or np.any(rows < 0) or np.any(rows >= len(origin)):
            raise ValueError("copy wave contains invalid Segment rows")
        if len(set(rows.tolist())) != len(rows) or any(int(row) in seen for row in rows):
            raise ValueError("batch list repeats a Segment")
        if np.any(realized[rows] != origin[rows]):
            raise ValueError("migration source is stale")
        before = current.copy()
        incoming = np.bincount(target[rows], weights=live[rows], minlength=count).astype(np.int64)
        outgoing = np.bincount(origin[rows], weights=live[rows], minlength=count).astype(np.int64)
        peak = before + incoming
        after = before + incoming - outgoing
        if np.any(peak > execution) or np.any(peak > soft) or np.any(after > planned) or np.any(after < 0):
            raise ValueError("declared M-before-D batch violates P/E")
        ratio = peak / execution
        active = incoming > 0
        all_peaks.extend(ratio[active].tolist())
        waves.append({"index": index, "segments": len(rows), "segment_rows": rows.tolist(),
                      "copy_tib": float(live[rows].sum() / 2**28),
                      "max_peak_over_execution": float(ratio.max()),
                      "receiving_ssds": int(active.sum()),
                      "ssds_ge_90pct": int(np.sum(ratio >= .90)),
                      "ssds_ge_95pct": int(np.sum(ratio >= .95)),
                      "ssds_ge_99pct": int(np.sum(ratio >= .99)),
                      "live_before_pages": before.tolist(),
                      "incoming_pages": incoming.tolist(), "outgoing_pages": outgoing.tolist(),
                      "copy_peak_pages": peak.tolist(), "live_after_pages": after.tolist()})
        seen.update(rows.tolist()); realized[rows] = target[rows]; current = after
    expected = set(np.flatnonzero(origin != target).tolist())
    complete = seen == expected and np.array_equal(realized, target)
    ratios = np.asarray(all_peaks)
    return {"complete": complete, "batches": len(batches),
            "segments": len(seen), "copy_tib": float(live[list(seen)].sum() / 2**28),
            "maximum_copy_peak_over_execution": float(ratios.max()) if len(ratios) else 0,
            "median_receiving_peak_over_execution": float(np.median(ratios)) if len(ratios) else 0,
            "p95_receiving_peak_over_execution": float(np.quantile(ratios, .95)) if len(ratios) else 0,
            "receiving_ssd_waves_ge95pct": int(np.sum(ratios >= .95)),
            "audit_seconds": perf_counter() - started, "waves": waves}

