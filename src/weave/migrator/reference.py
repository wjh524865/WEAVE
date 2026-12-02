"""Compile role pool supply into a whole-Segment reference layout."""
from __future__ import annotations

import numpy as np
from time import perf_counter
from weave.cluster.policies.migration.placement_resources import integer_balance_bounds
from weave.migrator.model import solver_time_left

def assign_pool_members(
    *,
    segment_ids: tuple[str, ...],
    volume_ids: tuple[str, ...],
    origin: np.ndarray,
    movable: np.ndarray,
    pools: np.ndarray,
    host: np.ndarray,
    live: np.ndarray,
    profiles: np.ndarray,
    role_columns: np.ndarray,
    role_masks: tuple[np.ndarray, ...],
    write_tolerance: float,
    live_tolerance: float,
    planned_limits: np.ndarray | None = None,
    deadline: float | None = None,
    retain: np.ndarray | None = None,
) -> np.ndarray:
    """Distribute each compiled pool by per-component and H/V deficits."""

    neutral = len(role_masks)
    result = origin.copy()
    ssd_host = np.zeros(len(role_columns), dtype=np.int64)
    ssd_live = np.zeros(len(role_columns), dtype=np.int64)
    ssd_components = np.zeros((len(role_columns), profiles.shape[1]))
    volume_counts: list[dict[str, int]] = [dict() for _ in role_columns]
    global_h = float(host.sum()) / len(role_columns)
    global_v = float(live.sum()) / len(role_columns)
    h_upper = global_h * (1.0 + write_tolerance)
    v_upper = global_v * (1.0 + live_tolerance)
    current_pools = role_columns[origin].copy()
    current_pools[current_pools < 0] = neutral
    # A Segment already resident in its compiled role pool contributes the
    # same pool composition without any migration. Keep it in place and use
    # only cross-pool arrivals to fill per-SSD H/live/component deficits.
    fixed = (~movable) | ((current_pools == pools) if retain is None else retain)
    for row in np.flatnonzero(fixed):
        ssd = int(origin[row])
        ssd_host[ssd] += int(host[row])
        ssd_live[ssd] += int(live[row])
        ssd_components[ssd] += int(host[row]) * profiles[row]
        volume = volume_ids[row]
        volume_counts[ssd][volume] = volume_counts[ssd].get(volume, 0) + 1

    for pool in range(neutral + 1):
        solver_time_left(1, deadline)
        disks = np.flatnonzero(
            role_columns == pool if pool < neutral else role_columns < 0
        )
        rows = np.flatnonzero((~fixed) & (pools == pool))
        if not len(disks):
            if len(rows): raise ValueError("pool assignment uses a zero-device role")
            continue
        pool_host = int(host[rows].sum()) + int(ssd_host[disks].sum())
        pool_live = int(live[rows].sum()) + int(ssd_live[disks].sum())
        pool_components = (
            (host[rows, None] * profiles[rows]).sum(axis=0)
            + ssd_components[disks].sum(axis=0)
        )
        target_h = pool_host / len(disks)
        target_v = pool_live / len(disks)
        target_c = pool_components / len(disks)
        ordered = sorted(
            (int(row) for row in rows),
            key=lambda row: (
                -max(
                    int(host[row]) / max(1.0, target_h),
                    int(live[row]) / max(1.0, target_v),
                ),
                segment_ids[row],
            ),
        )
        for number,row in enumerate(ordered):
            if number%256==0:
                solver_time_left(1,deadline)
            relevant = (
                role_masks[pool]
                if pool < neutral
                else profiles[row] > 0.05
            )
            components = np.flatnonzero(relevant)
            best = None
            for raw_ssd in disks:
                ssd = int(raw_ssd)
                collision = volume_counts[ssd].get(volume_ids[row], 0)
                h_after = (ssd_host[ssd] + int(host[row])) / max(1.0, target_h)
                v_after = (ssd_live[ssd] + int(live[row])) / max(1.0, target_v)
                h_absolute = ssd_host[ssd] + int(host[row])
                v_absolute = ssd_live[ssd] + int(live[row])
                v_limit = v_upper if planned_limits is None else min(v_upper, planned_limits[ssd])
                hard_resource = (
                    max(h_absolute - h_upper, 0.0) / max(global_h, 1.0)
                    + max(v_absolute - v_limit, 0.0) / max(global_v, 1.0)
                )
                resource_peak = max(h_after, v_after)
                resource_sum = h_after + v_after
                if len(components):
                    c_after = (
                        ssd_components[ssd, components]
                        + int(host[row]) * profiles[row, components]
                    ) / np.maximum(target_c[components], 1.0)
                    component_peak = float(c_after.max())
                    component_sum = float(c_after.sum())
                else:
                    component_peak = 0.0
                    component_sum = 0.0
                key = (
                    hard_resource > 0.0,
                    hard_resource,
                    collision,
                    resource_peak,
                    resource_sum,
                    component_peak,
                    component_sum,
                    ssd != int(origin[row]),
                    ssd,
                )
                if best is None or key < best[0]:
                    best = (key, ssd)
            ssd = int(best[1])
            result[row] = ssd
            ssd_host[ssd] += int(host[row])
            ssd_live[ssd] += int(live[row])
            ssd_components[ssd] += int(host[row]) * profiles[row]
            volume = volume_ids[row]
            volume_counts[ssd][volume] = volume_counts[ssd].get(volume, 0) + 1
    return result

def repair_live_balance(
    *, mapping: np.ndarray, movable: np.ndarray, host: np.ndarray,
    live: np.ndarray, volume_ids: tuple[str, ...], role_columns: np.ndarray,
    write_tolerance: float, live_tolerance: float, deadline: float | None = None,
) -> tuple[np.ndarray, int]:
    """Keep the deterministic live-complement rule; batch donor arithmetic.

    Direct moves and bounded swaps preserve their original resource/collision
    tests and tie order. No quadratic Python scan over donor pairs is needed.
    """
    result=mapping.copy();D=len(role_columns)
    if not len(result):return result,0
    hl,hh=integer_balance_bounds(host,D,write_tolerance);vl,vh=integer_balance_bounds(live,D,live_tolerance)
    H=np.bincount(result,weights=host,minlength=D).astype(np.int64)
    V=np.bincount(result,weights=live,minlength=D).astype(np.int64)
    _,codes=np.unique(volume_ids,return_inverse=True);counts=np.zeros((D,int(codes.max())+1),dtype=np.int64)
    np.add.at(counts,(result,codes),1);repairs=0
    while True:
        solver_time_left(1,deadline);targets=np.flatnonzero(V<vl)
        if not len(targets):break
        progress=False
        for target in sorted(targets,key=lambda d:V[d]):
            solver_time_left(1,deadline)
            donors=np.flatnonzero(movable&(result!=target)&(role_columns[result]==role_columns[target]))
            source=result[donors];pages=live[donors];writes=host[donors];volume=codes[donors]
            sv=V[source]-pages;tv=V[target]+pages;sh=H[source]-writes;th=H[target]+writes
            before=np.maximum(counts[source,volume]-1,0)+np.maximum(counts[target,volume]-1,0)
            after=np.maximum(counts[source,volume]-2,0)+counts[target,volume]
            direct=(pages>0)&(sv>=vl)&(tv<=vh)&(sh>=hl)&(th<=hh)&(after<=before)
            candidates=np.flatnonzero(direct)
            if len(candidates):
                order=np.lexsort((donors[candidates],-pages[candidates]/np.maximum(writes[candidates],1),np.abs(vl-tv[candidates])))
                j=candidates[order[0]];row=donors[j];src=source[j];vol=volume[j]
                result[row]=target;H[src]=sh[j];H[target]=th[j];V[src]=sv[j];V[target]=tv[j]
                counts[src,vol]-=1;counts[target,vol]+=1;repairs+=1;progress=True;continue
            local=np.flatnonzero(movable&(result==target))
            local=local[np.lexsort((local,live[local]/np.maximum(host[local],1)))[:128]]
            donors=donors[np.lexsort((donors,-live[donors]/np.maximum(host[donors],1)))[:512]]
            source=result[donors];donor_volume=codes[donors];best=None
            for row in local:
                solver_time_left(1,deadline)
                th=H[target]-host[row]+host[donors];tv=V[target]-live[row]+live[donors]
                sh=H[source]-host[donors]+host[row];sv=V[source]-live[donors]+live[row]
                vol=codes[row];t0=counts[target,vol];s0=counts[source,vol]
                t1=counts[target,donor_volume];s1=counts[source,donor_volume]
                before=np.maximum(t0-1,0)+np.maximum(s0-1,0)+np.maximum(t1-1,0)+np.maximum(s1-1,0)
                after=np.maximum(t0-2,0)+s0+t1+np.maximum(s1-2,0)
                delta=np.where(vol==donor_volume,0,after-before)
                allowed=(th>=hl)&(th<=hh)&(tv>V[target])&(tv<=vh)&(sh>=hl)&(sh<=hh)&(sv>=vl)&(sv<=vh)&(delta<=0)
                candidates=np.flatnonzero(allowed)
                if not len(candidates):continue
                order=np.lexsort((donors[candidates],delta[candidates],np.abs(vl-tv[candidates])))
                j=candidates[order[0]];key=(abs(vl-tv[j]),delta[j],row,donors[j])
                if best is None or key<best[0]:best=(key,row,donors[j],source[j],th[j],tv[j],sh[j],sv[j])
            if best is None:continue
            _,row,donor,src,th,tv,sh,sv=best;vol=codes[row];other=codes[donor]
            result[row]=src;result[donor]=target;H[target]=th;H[src]=sh;V[target]=tv;V[src]=sv
            if vol!=other:
                counts[target,vol]-=1;counts[src,vol]+=1;counts[src,other]-=1;counts[target,other]+=1
            repairs+=2;progress=True
        if not progress:break
    return result,repairs

