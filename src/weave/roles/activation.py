"""Event-driven role-catalog activation and refresh control."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from typing import Any

import numpy as np

from weave.roles.model import RoleGenerationRequest


@dataclass(frozen=True)
class RoleActivationConfig:
    """Representation-independent load-change and stabilization thresholds.

    One TV threshold intentionally serves two related tests: distance from the
    load that produced the active catalog detects a material change, while
    distance between adjacent windows establishes that the changed load has
    settled.  State, rather than a second numeric threshold, supplies the
    hysteresis: the window that first detects change can never publish.
    """

    total_variation_threshold: float = 0.10
    required_stable_pairs: int = 1

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.total_variation_threshold)
            or not 0.0 <= self.total_variation_threshold <= 1.0
        ):
            raise ValueError("total_variation_threshold must be in [0, 1]")
        if (
            type(self.required_stable_pairs) is not int
            or self.required_stable_pairs <= 0
        ):
            raise ValueError("required_stable_pairs must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_variation_threshold": self.total_variation_threshold,
            "minimum_overlap": 1.0 - self.total_variation_threshold,
            "required_stable_pairs": self.required_stable_pairs,
            "change_reference": "active_catalog_load_anchor",
            "stability_reference": "previous_profile_window",
            "refresh_semantics": "change_then_restabilize_once",
        }


@dataclass(frozen=True)
class RoleActivationDecision:
    """One causal update decision; publication never implies migration."""

    snapshot_id: str
    previous_snapshot_id: str | None
    representation_id: str
    total_variation: float | None
    overlap: float | None
    active_snapshot_id: str | None
    active_total_variation: float | None
    known_profile_weight_share: float
    stable_pair: bool
    stable_pair_streak: int
    activated: bool
    activated_now: bool
    refresh_pending: bool
    publish_catalog: bool
    new_snapshot: bool
    reason: str

    @property
    def migration_allowed(self) -> bool:
        return self.activated and not self.refresh_pending

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "previous_snapshot_id": self.previous_snapshot_id,
            "representation_id": self.representation_id,
            "total_variation": self.total_variation,
            "overlap": self.overlap,
            "active_snapshot_id": self.active_snapshot_id,
            "active_total_variation": self.active_total_variation,
            "known_profile_weight_share": self.known_profile_weight_share,
            "stable_pair": self.stable_pair,
            "stable_pair_streak": self.stable_pair_streak,
            "activated": self.activated,
            "activated_now": self.activated_now,
            "refresh_pending": self.refresh_pending,
            "publish_catalog": self.publish_catalog,
            "new_snapshot": self.new_snapshot,
            "migration_allowed": self.migration_allowed,
            "reason": self.reason,
        }


class RoleActivationGate:
    """Refresh roles only after the active load changes and settles again.

    Before the first catalog, adjacent stable windows activate role generation.
    Afterwards the active catalog is reused while the current cluster profile
    remains close to the profile that produced it.  A material departure first
    enters a pending state; only later adjacent stable windows may publish one
    replacement.  A transient departure that returns to the active profile is
    cancelled without regenerating roles.
    """

    def __init__(self, config: RoleActivationConfig | None = None) -> None:
        self.config = config or RoleActivationConfig()
        self._previous_snapshot_id: str | None = None
        self._representation_id: str | None = None
        self._component_labels: tuple[str, ...] | None = None
        self._device_count: int | None = None
        self._previous_profile: np.ndarray | None = None
        self._previous_fingerprint: str | None = None
        self._stable_pair_streak = 0
        self._adjacency_broken = False
        self._activated = False
        self._active_snapshot_id: str | None = None
        self._active_profile: np.ndarray | None = None
        self._refresh_pending = False
        self._last_decision: RoleActivationDecision | None = None

    def reset_adjacent_stability(self) -> None:
        """Break the next stability pair while preserving active-anchor drift tests."""
        self._stable_pair_streak = 0
        self._adjacency_broken = True

    @staticmethod
    def cluster_profile(
        request: RoleGenerationRequest,
    ) -> tuple[np.ndarray, float]:
        """Return the 2-WSS observation-mass-weighted cluster profile."""

        weights = np.asarray(request.profile_window_pages, dtype=np.float64)
        known = request.known_profile & (weights > 0.0)
        known_weight = float(weights[known].sum())
        total_weight = float(weights.sum())
        if known_weight <= 0.0 or total_weight <= 0.0:
            raise ValueError(
                "role activation requires positive known profile-window mass"
            )
        profile = np.sum(
            request.profiles[known] * weights[known, None], axis=0
        ) / known_weight
        if not np.isclose(profile.sum(), 1.0, atol=1e-10):
            raise AssertionError("cluster role-activation profile lost unit mass")
        profile.setflags(write=False)
        return profile, known_weight / total_weight

    @staticmethod
    def _fingerprint(request: RoleGenerationRequest) -> str:
        digest = hashlib.sha256()
        for value in (
            request.snapshot_id,
            request.representation_id,
            str(request.device_count),
            *request.component_labels,
            *request.segment_ids,
        ):
            digest.update(value.encode("utf-8"))
            digest.update(b"\0")
        for array in (
            request.profiles,
            request.profile_window_pages,
            request.host_write_pages,
            request.live_pages,
            request.mature,
        ):
            digest.update(np.ascontiguousarray(array).view(np.uint8))
        return digest.hexdigest()

    def evaluate(self, request: RoleGenerationRequest) -> RoleActivationDecision:
        """Consume one unique closed-window request in causal order."""

        current, known_share = self.cluster_profile(request)
        fingerprint = self._fingerprint(request)
        if self._previous_snapshot_id == request.snapshot_id:
            if fingerprint != self._previous_fingerprint:
                raise ValueError(
                    "a role snapshot identity was reused with different content"
                )
            if self._last_decision is None:
                raise AssertionError("duplicate role snapshot lacks a prior decision")
            return replace(
                self._last_decision,
                publish_catalog=False,
                activated_now=False,
                new_snapshot=False,
                reason="duplicate_snapshot",
            )

        if self._representation_id is None:
            self._representation_id = request.representation_id
            self._component_labels = request.component_labels
            self._device_count = request.device_count
        elif (
            request.representation_id != self._representation_id
            or request.component_labels != self._component_labels
            or request.device_count != self._device_count
        ):
            raise ValueError(
                "role activation comparisons require one representation and device pool"
            )

        previous_snapshot_id = self._previous_snapshot_id
        total_variation = None
        overlap = None
        stable_pair = False
        active_total_variation = (
            float(0.5 * np.abs(self._active_profile - current).sum())
            if self._active_profile is not None
            else None
        )
        activated_now = False
        publish = False
        if self._previous_profile is None:
            reason = "awaiting_previous_window"
        else:
            total_variation = float(
                0.5 * np.abs(self._previous_profile - current).sum()
            )
            overlap = 1.0 - total_variation
            stable_pair = (
                total_variation
                <= self.config.total_variation_threshold + 1e-12
                and not self._adjacency_broken
            )
            if not self._activated:
                self._stable_pair_streak = (
                    self._stable_pair_streak + 1 if stable_pair else 0
                )
                if (
                    self._stable_pair_streak
                    >= self.config.required_stable_pairs
                ):
                    self._activated = True
                    self._active_snapshot_id = request.snapshot_id
                    self._active_profile = current
                    activated_now = True
                    publish = True
                    reason = "initial_catalog_publish"
                elif stable_pair:
                    reason = "awaiting_initial_stability"
                else:
                    reason = "initial_load_unstable"
            elif not self._refresh_pending:
                self._stable_pair_streak = 0
                if active_total_variation is None:
                    raise AssertionError("active catalog lacks its load anchor")
                if (
                    active_total_variation
                    <= self.config.total_variation_threshold + 1e-12
                ):
                    reason = "active_catalog_reused"
                else:
                    # Change detection and refresh cannot occur on the same
                    # window.  A later stable pair must confirm the new load.
                    self._refresh_pending = True
                    reason = "load_change_detected"
            else:
                if active_total_variation is None:
                    raise AssertionError("pending refresh lacks its load anchor")
                if (
                    active_total_variation
                    <= self.config.total_variation_threshold + 1e-12
                ):
                    self._refresh_pending = False
                    self._stable_pair_streak = 0
                    reason = "load_returned_to_active"
                else:
                    self._stable_pair_streak = (
                        self._stable_pair_streak + 1 if stable_pair else 0
                    )
                    if (
                        self._stable_pair_streak
                        >= self.config.required_stable_pairs
                    ):
                        publish = True
                        self._active_snapshot_id = request.snapshot_id
                        self._active_profile = current
                        self._refresh_pending = False
                        reason = "changed_load_catalog_publish"
                    elif stable_pair:
                        reason = "awaiting_changed_load_stability"
                    else:
                        reason = "changed_load_unstable"

        decision = RoleActivationDecision(
            snapshot_id=request.snapshot_id,
            previous_snapshot_id=previous_snapshot_id,
            representation_id=request.representation_id,
            total_variation=total_variation,
            overlap=overlap,
            active_snapshot_id=self._active_snapshot_id,
            active_total_variation=active_total_variation,
            known_profile_weight_share=known_share,
            stable_pair=stable_pair,
            stable_pair_streak=self._stable_pair_streak,
            activated=self._activated,
            activated_now=activated_now,
            refresh_pending=self._refresh_pending,
            publish_catalog=publish,
            new_snapshot=True,
            reason=reason,
        )
        self._adjacency_broken = False
        self._previous_snapshot_id = request.snapshot_id
        self._previous_profile = current
        self._previous_fingerprint = fingerprint
        self._last_decision = decision
        return decision


__all__ = [
    "RoleActivationConfig",
    "RoleActivationDecision",
    "RoleActivationGate",
]
