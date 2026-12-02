"""baselines.curve.allocation: paper comparison implementation."""
from __future__ import annotations
from typing import Mapping
from baselines.curve.grouping import ProfileGroupDraft
from weave.placement.model import SSDDeviceSpec
from typing import Sequence
import math
from weave.cluster.policies.migration.matching import maximum_weight_assignment


class PlacementClassPlanningError(ValueError):
    """Raised when Profile Groups cannot receive feasible Class Homes."""


def assign_homes_by_live_residency(
    *,
    devices: Sequence[SSDDeviceSpec],
    assignments: Mapping[str, int],
    segment_to_group: Mapping[str, str],
    group_to_class: Mapping[str, str],
    live_pages_by_segment: Mapping[str, int],
    home_quotas: Mapping[str, int],
    class_wss_blocks: Mapping[str, float] | None = None,
    segment_write_blocks: Mapping[str, int] | None = None,
    class_write_blocks: Mapping[str, float] | None = None,
    home_wss_capacity_blocks: int | None = None,
) -> dict[str, list[int]]:
    """Match Home slots by capacity, background write burden, then residency."""

    slots = [
        class_id
        for class_id in sorted(home_quotas)
        for _ in range(home_quotas[class_id])
    ]
    ordered_devices = tuple(sorted(devices, key=lambda item: item.ssd_id))
    residency = {
        (device.ssd_id, class_id): 0.0
        for device in ordered_devices
        for class_id in home_quotas
    }
    residency_write = dict.fromkeys(residency, 0.0)
    total_live_pages = {device.ssd_id: 0.0 for device in ordered_devices}
    total_write_blocks = {device.ssd_id: 0.0 for device in ordered_devices}
    for segment_id, ssd_id in assignments.items():
        live_pages = float(live_pages_by_segment.get(segment_id, 0))
        write_blocks = float(
            segment_write_blocks.get(segment_id, 0)
            if segment_write_blocks is not None
            else 0
        )
        total_live_pages[ssd_id] += live_pages
        total_write_blocks[ssd_id] += write_blocks
        group_id = segment_to_group.get(segment_id)
        if group_id is None:
            continue
        class_id = group_to_class[group_id]
        residency[(ssd_id, class_id)] += live_pages
        residency_write[(ssd_id, class_id)] += write_blocks
    maximum_retained_pages = max(1.0, sum(residency.values()))
    background_write = {
        (device.ssd_id, class_id): (
            total_write_blocks[device.ssd_id]
            - residency_write[(device.ssd_id, class_id)]
        )
        for device in ordered_devices
        for class_id in home_quotas
    }
    background_order = {
        class_id: {
            value: rank
            for rank, value in enumerate(sorted({
                background_write[(device.ssd_id, class_id)]
                for device in ordered_devices
            }))
        }
        for class_id in home_quotas
    }
    expected_write_by_class = {
        class_id: (
            float(class_write_blocks[class_id]) / home_quotas[class_id]
            if class_write_blocks is not None
            else 0.0
        )
        for class_id in home_quotas
    }
    class_write_order = {
        value: rank
        for rank, value in enumerate(sorted(set(expected_write_by_class.values())))
    }
    maximum_conflict_total = max(1, len(ordered_devices) ** 3)
    conflict_scale = maximum_retained_pages + 1.0
    overflow_scale = (maximum_conflict_total + 1) * conflict_scale
    matrix = []
    for device in ordered_devices:
        row = []
        for class_id in slots:
            overflow = 0.0
            if class_wss_blocks is not None and home_wss_capacity_blocks is not None:
                expected_class_wss = (
                    float(class_wss_blocks[class_id]) / home_quotas[class_id]
                )
                overflow = max(
                    0.0,
                    total_live_pages[device.ssd_id]
                    - residency[(device.ssd_id, class_id)]
                    + expected_class_wss
                    - home_wss_capacity_blocks,
                )
            write_conflict = (
                background_order[class_id][
                    background_write[(device.ssd_id, class_id)]
                ]
                * class_write_order[expected_write_by_class[class_id]]
            )
            row.append(
                residency[(device.ssd_id, class_id)]
                - write_conflict * conflict_scale
                - math.ceil(overflow) * overflow_scale
            )
        matrix.append(row)
    columns = maximum_weight_assignment(matrix)
    homes = {class_id: [] for class_id in home_quotas}
    for row, column in enumerate(columns):
        homes[slots[column]].append(ordered_devices[row].ssd_id)
    return homes


def allocate_write_weighted_homes(
    minimum: Mapping[str, int],
    class_write_blocks: Mapping[str, float],
    device_count: int,
) -> dict[str, int]:
    """Meet declared Home minima, then allocate by historical write burden."""

    if sum(minimum.values()) > device_count:
        raise PlacementClassPlanningError(
            "WSS-capacity Home minima exceed the available SSD count"
        )
    class_ids = tuple(sorted(minimum))
    if sum(max(0.0, class_write_blocks[item]) for item in class_ids) <= 0.0:
        raise PlacementClassPlanningError("Placement Classes contain no writes")
    quotas = dict(minimum)
    while sum(quotas.values()) < device_count:
        target = min(
            class_ids,
            key=lambda class_id: (
                -class_write_blocks[class_id] / quotas[class_id],
                -class_write_blocks[class_id],
                class_id,
            ),
        )
        quotas[target] += 1
    return quotas


def profile_group_coverage(
    groups: Sequence[ProfileGroupDraft],
    *,
    metric,
    target: float,
) -> set[str]:
    total = sum(float(metric(item)) for item in groups)
    if total <= 0.0:
        return set()
    selected: set[str] = set()
    cumulative = 0.0
    for item in sorted(
        groups,
        key=lambda candidate: (-float(metric(candidate)), candidate.profile_group_id),
    ):
        if cumulative / total >= target:
            break
        selected.add(item.profile_group_id)
        cumulative += float(metric(item))
    return selected
