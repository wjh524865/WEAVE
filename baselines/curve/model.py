"""baselines.curve.model: paper comparison implementation."""
from __future__ import annotations
from typing import Any
from enum import Enum
from weave.features.lifecycle import LifecycleFeature
from typing import Mapping
from weave.features.retention import RetentionBinding
from typing import Tuple
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field


class EvidenceState(str, Enum):
    """Maturity of one Segment's profile-group assignment."""

    PRIOR = "PRIOR"
    TENTATIVE = "TENTATIVE"
    BOUND = "BOUND"


class PlacementClassKind(str, Enum):
    ORDINARY = "ordinary"
    TAIL = "tail"


class ProfileGroupDisposition(str, Enum):
    MAJOR = "major"
    SHARED_TAIL = "shared_tail"


@dataclass(frozen=True)
class CurveSegmentState:
    segment_id: str
    evidence_state: EvidenceState
    tentative_profile_group_id: str | None = None
    bound_profile_group_id: str | None = None
    stable_assignment_windows: int = 0
    last_counted_window_start_us: int | None = None
    last_counted_window_end_us: int | None = None
    last_observed_window_start_us: int | None = None
    last_observed_window_end_us: int | None = None
    retention_binding: RetentionBinding | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "evidence_state": self.evidence_state.value,
            "tentative_profile_group_id": self.tentative_profile_group_id,
            "bound_profile_group_id": self.bound_profile_group_id,
            "stable_assignment_windows": self.stable_assignment_windows,
            "last_counted_window_start_us": self.last_counted_window_start_us,
            "last_counted_window_end_us": self.last_counted_window_end_us,
            "last_observed_window_start_us": self.last_observed_window_start_us,
            "last_observed_window_end_us": self.last_observed_window_end_us,
            **({"retention_binding": asdict(self.retention_binding)}
               if self.retention_binding is not None else {}),
        }


@dataclass(frozen=True)
class ProfileGroupState:
    profile_group_id: str
    prototype: LifecycleFeature
    placement_class_id: str
    member_count: int
    long_term_write_blocks: float
    planned_wss_blocks: float
    write_share: float
    wss_share: float
    disposition: ProfileGroupDisposition
    compatible_placement_class_order: Tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_group_id": self.profile_group_id,
            "prototype": list(self.prototype.values),
            "placement_class_id": self.placement_class_id,
            "member_count": self.member_count,
            "long_term_write_blocks": self.long_term_write_blocks,
            "planned_wss_blocks": self.planned_wss_blocks,
            "write_share": self.write_share,
            "wss_share": self.wss_share,
            "disposition": self.disposition.value,
            "compatible_placement_class_order": list(
                self.compatible_placement_class_order
            ),
        }


@dataclass(frozen=True)
class HomePoolState:
    """One shared ownership and elastic-capacity accounting unit in a Home."""

    home_pool_id: str
    placement_class_id: str
    ssd_ids: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.home_pool_id:
            raise ValueError("home_pool_id must be non-empty")
        if not self.placement_class_id:
            raise ValueError("placement_class_id must be non-empty")
        if not self.ssd_ids:
            raise ValueError("Home Pool must contain at least one SSD")
        if len(set(self.ssd_ids)) != len(self.ssd_ids):
            raise ValueError("Home Pool contains duplicate SSD ids")

    def to_dict(self) -> dict[str, Any]:
        return {
            "home_pool_id": self.home_pool_id,
            "placement_class_id": self.placement_class_id,
            "ssd_ids": list(self.ssd_ids),
            "device_count": len(self.ssd_ids),
        }


@dataclass(frozen=True)
class PlacementClassState:
    class_id: str
    kind: PlacementClassKind
    home_pools: Tuple[HomePoolState, ...]
    profile_group_ids: Tuple[str, ...]
    prototype: LifecycleFeature | None
    long_term_write_blocks: float
    planned_wss_blocks: float
    member_count: int

    def __post_init__(self) -> None:
        if not self.home_pools:
            raise ValueError("Placement Class must contain at least one Home Pool")
        if any(
            home_pool.placement_class_id != self.class_id
            for home_pool in self.home_pools
        ):
            raise ValueError("Home Pool Placement Class identity mismatch")
        pool_ids = [home_pool.home_pool_id for home_pool in self.home_pools]
        if len(set(pool_ids)) != len(pool_ids):
            raise ValueError("Placement Class contains duplicate Home Pool ids")
        ssd_ids = [
            ssd_id
            for home_pool in self.home_pools
            for ssd_id in home_pool.ssd_ids
        ]
        if len(set(ssd_ids)) != len(ssd_ids):
            raise ValueError("SSD belongs to multiple Home Pools in one Class Home")

    @property
    def home_ssd_ids(self) -> Tuple[int, ...]:
        return tuple(
            ssd_id
            for home_pool in self.home_pools
            for ssd_id in home_pool.ssd_ids
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "kind": self.kind.value,
            "home_pools": [home_pool.to_dict() for home_pool in self.home_pools],
            "home_device_count": len(self.home_ssd_ids),
            "profile_group_ids": list(self.profile_group_ids),
            "prototype": (
                list(self.prototype.values) if self.prototype is not None else None
            ),
            "long_term_write_blocks": self.long_term_write_blocks,
            "planned_wss_blocks": self.planned_wss_blocks,
            "member_count": self.member_count,
        }


@dataclass(frozen=True)
class VolumeProfileGroup:
    """One Volume's round-frozen Bound and qualified Tentative population."""

    volume_id: str
    profile_group_id: str
    placement_class_id: str
    segment_ids: Tuple[str, ...]
    historical_burst: float
    robust_peak_write_blocks: float
    mean_write_blocks: float
    target_peak_write_blocks: float
    requested_spread_ssds: int
    achievable_spread_ssds: int
    co_location_limit: int
    unspreadable_peak_pressure: bool
    tentative_segment_ids: Tuple[str, ...] = ()

    @property
    def bound_segment_ids(self) -> Tuple[str, ...]:
        tentative = set(self.tentative_segment_ids)
        return tuple(sid for sid in self.segment_ids if sid not in tentative)

    @property
    def group_id(self) -> str:
        return f"{self.volume_id}::{self.profile_group_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "volume_id": self.volume_id,
            "profile_group_id": self.profile_group_id,
            "placement_class_id": self.placement_class_id,
            "segment_ids": list(self.segment_ids),
            "segment_count": len(self.segment_ids),
            "bound_segment_ids": list(self.bound_segment_ids),
            "tentative_segment_ids": list(self.tentative_segment_ids),
            "bound_segment_count": len(self.bound_segment_ids),
            "tentative_segment_count": len(self.tentative_segment_ids),
            "historical_burst": self.historical_burst,
            "robust_peak_write_blocks": self.robust_peak_write_blocks,
            "mean_write_blocks": self.mean_write_blocks,
            "target_peak_write_blocks": self.target_peak_write_blocks,
            "requested_spread_ssds": self.requested_spread_ssds,
            "achievable_spread_ssds": self.achievable_spread_ssds,
            "co_location_limit": self.co_location_limit,
            "unspreadable_peak_pressure": self.unspreadable_peak_pressure,
        }


@dataclass(frozen=True)
class AffinityPlan:
    groups: Tuple[VolumeProfileGroup, ...]
    effective_affinity_by_group: Mapping[str, Tuple[int, ...]]
    selected_home_pools_by_group: Mapping[str, Tuple[str, ...]]
    elastic_capacity_by_home_pool: Mapping[str, int]
    elastic_usage_by_home_pool: Mapping[str, int]
    expansion_count: int
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "groups": [group.to_dict() for group in self.groups],
            "effective_affinity_by_group": {
                group_id: list(ssd_ids)
                for group_id, ssd_ids in sorted(
                    self.effective_affinity_by_group.items()
                )
            },
            "selected_home_pools_by_group": {
                group_id: list(home_pool_ids)
                for group_id, home_pool_ids in sorted(
                    self.selected_home_pools_by_group.items()
                )
            },
            "elastic_capacity_by_home_pool": dict(
                self.elastic_capacity_by_home_pool
            ),
            "elastic_usage_by_home_pool": dict(self.elastic_usage_by_home_pool),
            "expansion_count": self.expansion_count,
            "diagnostics": dict(self.diagnostics),
        }
