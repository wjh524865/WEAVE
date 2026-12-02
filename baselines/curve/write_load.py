"""baselines.curve.write_load: paper comparison implementation."""
from __future__ import annotations
from typing import Mapping
from typing import Sequence
from dataclasses import dataclass
import hashlib
import math
import time


@dataclass(frozen=True)
class WriteLoadGuardConfig:
    """Relative two-sided bands and a dimensionless joint-balance objective."""

    capacity_tolerance: float = 0.05
    write_tolerance: float = 0.20
    capacity_weight: float = 0.5
    write_weight: float = 0.5
    numerical_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or not 0.0 < value < 1.0 for value in (
            self.capacity_tolerance, self.write_tolerance,
        )):
            raise ValueError("resource band tolerances must be finite and between zero and one")
        if (any(not math.isfinite(value) or value < 0.0
                for value in (self.capacity_weight, self.write_weight))
                or not math.isclose(self.capacity_weight + self.write_weight, 1.0,
                                    rel_tol=0.0, abs_tol=1e-12)):
            raise ValueError("resource weights must be non-negative and sum to one")
        if not math.isfinite(self.numerical_tolerance) or self.numerical_tolerance < 0:
            raise ValueError("numerical_tolerance must be finite and non-negative")

    def to_dict(self) -> dict[str, float]:
        return dict(vars(self))


def preserved_resource_band(
    before_ratio: float, after_ratio: float, *, half_width: float, tolerance: float,
) -> bool:
    """Preserve an in-band value; let outliers approach without crossing sides.

    A pre-existing outlier is not required to recover in a single indivisible
    move. The boundary is relative to the latest ledger, never a stale peak.
    """
    return (
        min(before_ratio, 1.0 - half_width) - tolerance
        <= after_ratio
        <= max(before_ratio, 1.0 + half_width) + tolerance
    )


@dataclass(frozen=True)
class DeviceWriteLoad:
    total_write_blocks: int
    total_ratio: float

    def to_dict(self) -> dict[str, int | float]:
        return dict(vars(self))


@dataclass(frozen=True)
class ClusterWriteLoad:
    max_to_mean: float
    mean_device_ratio_variance: float
    total_write_blocks: int
    devices: Mapping[int, DeviceWriteLoad]

    def to_dict(self) -> dict[str, object]:
        return {
            "max_to_mean": self.max_to_mean,
            "mean_device_ratio_variance": self.mean_device_ratio_variance,
            "total_write_blocks": self.total_write_blocks,
            "devices": {
                str(ssd): row.to_dict() for ssd, row in sorted(self.devices.items())
            },
        }


@dataclass(frozen=True)
class WriteLoadEvaluation:
    accepted: bool
    reason: str | None
    phase: str
    changes: Mapping[str, int]
    affected_devices: Mapping[int, DeviceWriteLoad]
    max_to_mean: float
    mean_device_ratio_variance: float
    source_excess_before: float
    source_excess_after: float
    blocked_ssds: tuple[int, ...]
    ledger_version: int


@dataclass(frozen=True)
class CausalHostWriteWindow:
    """Exact per-Segment totals in one logical window; no temporal buckets."""
    totals: Mapping[str, int]
    slots: tuple[int, int]
    decision_timestamp_us: int

    def __post_init__(self):
        if self.slots[1] <= self.slots[0] or any(type(v) is not int or v < 0 for v in self.totals.values()):
            raise ValueError("invalid causal write window")


class HistoricalWriteLoadTracker:
    """Keep fixed-window totals for every resident, including immovable objects.

    Every SSD shares the same full lookback duration. Comparing window totals
    therefore compares mean write rates without discarding idle time. Temporal
    Window totals preserve the reference algorithm without temporal burst data.
    """

    def __init__(
        self,
        *,
        snapshot: CausalHostWriteWindow,
        assignment: Mapping[str, int],
        ssd_ids: Sequence[int],
        config: WriteLoadGuardConfig,
    ) -> None:
        started = time.perf_counter()
        self.snapshot = snapshot
        self.config = config
        self.ssd_ids = tuple(sorted(ssd_ids))
        if not self.ssd_ids or len(set(self.ssd_ids)) != len(self.ssd_ids):
            raise ValueError("historical write-load accounting requires unique SSDs")
        if set(assignment.values()) - set(self.ssd_ids):
            raise ValueError("historical write-load mapping references an unknown SSD")
        self.assignment = dict(assignment)
        self.segment_totals = {sid: snapshot.totals[sid] for sid in assignment}
        self._device_totals = dict.fromkeys(self.ssd_ids, 0)
        for sid, ssd in assignment.items():
            self._device_totals[ssd] += self.segment_totals[sid]
        self._cluster_total = sum(self._device_totals.values())
        self._sumsq = sum(total * total for total in self._device_totals.values())
        self._device_metrics = {
            ssd: self._device_load(total) for ssd, total in self._device_totals.items()
        }
        self._ranked_devices = self._rank_devices()
        self.reference: ClusterWriteLoad | None = None
        self._initial_totals = dict(self._device_totals)
        self.write_repair_ssds: frozenset[int] = frozenset()
        self._ledger_version = 0
        self.source_fingerprint = self._source_fingerprint()
        self.build_seconds = time.perf_counter() - started
        self.candidate_evaluation_count = 0
        self.candidate_evaluation_seconds = 0.0
        self.incremental_apply_count = 0
        self.incremental_apply_seconds = 0.0
        self.full_validation_seconds = 0.0

    @property
    def total_write_blocks(self) -> int:
        return self._cluster_total

    @property
    def ledger_version(self) -> int:
        return self._ledger_version



    def _source_fingerprint(self) -> str:
        digest = hashlib.sha256(repr((self.snapshot.slots, self.snapshot.decision_timestamp_us)).encode())
        for sid, total in sorted(self.segment_totals.items()):
            digest.update(f"{sid}:{total}\n".encode())
        return digest.hexdigest()

    def _device_load(self, total: int) -> DeviceWriteLoad:
        ratio = total * len(self.ssd_ids) / self._cluster_total if self._cluster_total else 0.0
        return DeviceWriteLoad(total_write_blocks=total, total_ratio=ratio)

    def _rank_devices(self) -> tuple[int, ...]:
        return tuple(sorted(self.ssd_ids, key=lambda ssd: (-self._device_totals[ssd], ssd)))

    def _variance(self, sumsq: int) -> float:
        if not self._cluster_total:
            return 0.0
        # Integer accounting avoids accumulated floating-point error over moves.
        return max(0.0, sumsq * len(self.ssd_ids) / (self._cluster_total ** 2) - 1.0)

    def metrics(self) -> ClusterWriteLoad:
        return ClusterWriteLoad(
            max_to_mean=self._device_metrics[self._ranked_devices[0]].total_ratio,
            mean_device_ratio_variance=self._variance(self._sumsq),
            total_write_blocks=self._cluster_total,
            devices=dict(self._device_metrics),
        )

    def freeze_reference(self) -> ClusterWriteLoad:
        """Record round-start evidence; recipients use the current shadow ledger."""
        self.reference = self.metrics()
        return self.reference

    def begin_write_repair(self) -> frozenset[int]:
        self.write_repair_ssds = frozenset(
            ssd for ssd in self.ssd_ids if self.device_over_high(ssd)
        )
        return self.write_repair_ssds

    def device_load(self, ssd: int) -> DeviceWriteLoad:
        return self._device_metrics[ssd]

    def device_over_high(self, ssd: int) -> bool:
        return self._device_metrics[ssd].total_ratio > (
            1.0 + self.config.write_tolerance + self.config.numerical_tolerance
        )

    def device_recovered(self, ssd: int) -> bool:
        return not self.device_over_high(ssd)

    def _excess(self, row: DeviceWriteLoad) -> float:
        return max(0.0, row.total_ratio - 1.0 - self.config.write_tolerance)

    def total_high_excess(self) -> float:
        return sum(self._excess(row) for row in self._device_metrics.values())

    def _after_totals(self, changes: Mapping[str, int]) -> dict[int, int]:
        totals: dict[int, int] = {}
        for sid, target in changes.items():
            source = self.assignment[sid]
            if target not in self._device_totals:
                raise ValueError(f"historical write-load target is unknown: {target}")
            if source == target:
                continue
            blocks = self.segment_totals[sid]
            totals[source] = totals.get(source, self._device_totals[source]) - blocks
            totals[target] = totals.get(target, self._device_totals[target]) + blocks
        return totals

    def evaluate(self, changes: Mapping[str, int], *, phase: str) -> WriteLoadEvaluation:
        started = time.perf_counter()
        self.candidate_evaluation_count += 1
        if phase not in {"capacity", "write", "gc"}:
            raise ValueError(f"unknown Curve-cluster transition phase: {phase}")
        if self.reference is None:
            raise ValueError("write-load reference must be frozen at round start")
        totals = self._after_totals(changes)
        affected = {ssd: self._device_load(total) for ssd, total in totals.items()}
        source_ssds = {self.assignment[sid] for sid in changes}
        before_excess = sum(
            self._excess(self._device_metrics[ssd])
            for ssd in source_ssds
        )
        after_excess = sum(
            self._excess(affected.get(ssd, self._device_metrics[ssd]))
            for ssd in source_ssds
        )
        sumsq = self._sumsq + sum(
            total * total - self._device_totals[ssd] ** 2 for ssd, total in totals.items()
        )
        untouched_max = next((
            self._device_metrics[ssd].total_ratio
            for ssd in self._ranked_devices if ssd not in affected
        ), 0.0)
        max_ratio = max(untouched_max, max((row.total_ratio for row in affected.values()), default=0.0))
        tolerance = self.config.numerical_tolerance
        blocked = tuple(sorted(
            ssd for ssd, row in affected.items()
            if not preserved_resource_band(
                self._device_metrics[ssd].total_ratio, row.total_ratio,
                half_width=self.config.write_tolerance, tolerance=tolerance,
            )
        ))
        reason = "historical_write_band_blocked" if blocked else None
        if reason is None and phase == "write" and after_excess >= before_excess - tolerance:
            reason = "no_source_write_relief"
        result = WriteLoadEvaluation(
            accepted=reason is None,
            reason=reason,
            phase=phase,
            changes=dict(changes),
            affected_devices=affected,
            max_to_mean=max_ratio,
            mean_device_ratio_variance=self._variance(sumsq),
            source_excess_before=before_excess,
            source_excess_after=after_excess,
            blocked_ssds=blocked,
            ledger_version=self._ledger_version,
        )
        self.candidate_evaluation_seconds += time.perf_counter() - started
        return result

    def apply(self, evaluation: WriteLoadEvaluation) -> None:
        started = time.perf_counter()
        if not evaluation.accepted:
            raise ValueError("cannot apply a rejected write-load evaluation")
        if evaluation.ledger_version != self._ledger_version:
            raise ValueError("cannot apply a stale write-load evaluation")
        for ssd, row in evaluation.affected_devices.items():
            if row.total_write_blocks < 0:
                raise ValueError("historical write-load delta underflow")
            self._sumsq += row.total_write_blocks ** 2 - self._device_totals[ssd] ** 2
            self._device_totals[ssd] = row.total_write_blocks
            self._device_metrics[ssd] = row
        # Current membership replaces the old high/recovery hysteresis set.
        self.begin_write_repair()
        self.assignment.update(evaluation.changes)
        self._ranked_devices = self._rank_devices()
        self._ledger_version += 1
        self.incremental_apply_count += 1
        self.incremental_apply_seconds += time.perf_counter() - started

    def validate_exact(self) -> ClusterWriteLoad:
        """Verify scalar caches against the complete histories without a tail veto."""
        started = time.perf_counter()
        totals = dict.fromkeys(self.ssd_ids, 0)
        for sid, ssd in self.assignment.items():
            totals[ssd] += self.segment_totals[sid]
        if totals != self._device_totals or sum(totals.values()) != self._cluster_total:
            raise RuntimeError("incremental historical write totals are inconsistent")
        if self._sumsq != sum(total * total for total in totals.values()):
            raise RuntimeError("incremental historical write variance is inconsistent")
        if self._device_metrics != {ssd: self._device_load(total) for ssd, total in totals.items()}:
            raise RuntimeError("incremental historical write ratios are inconsistent")
        if self._ranked_devices != self._rank_devices():
            raise RuntimeError("incremental historical write ranking is inconsistent")
        for ssd, total in totals.items():
            if not preserved_resource_band(
                self._device_load(self._initial_totals[ssd]).total_ratio,
                self._device_load(total).total_ratio,
                half_width=self.config.write_tolerance,
                tolerance=self.config.numerical_tolerance,
            ):
                raise RuntimeError("final mean write load violates its initial two-sided band")
        self.full_validation_seconds += time.perf_counter() - started
        return self.metrics()

    def performance_diagnostics(self) -> dict[str, int | float]:
        return {
            "scalar_ledger_build_seconds": self.build_seconds,
            "candidate_evaluation_count": self.candidate_evaluation_count,
            "candidate_evaluation_seconds": self.candidate_evaluation_seconds,
            "incremental_apply_count": self.incremental_apply_count,
            "incremental_apply_seconds": self.incremental_apply_seconds,
            "full_validation_seconds": self.full_validation_seconds,
        }

    def stage_payload(self, label: str) -> dict[str, object]:
        return {"label": label, "metrics": self.metrics().to_dict(),
                "source": "causal_window_totals_without_burst"}
