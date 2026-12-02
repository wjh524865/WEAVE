"""Shared three-resource hard constraints for Segment -> whole-SSD placement."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Iterable, Sequence, Tuple

from weave.placement.model import SSDDeviceSpec, SegmentSpec


_TOL = 1e-9


class PlacementInputError(ValueError):
    """The placement problem is malformed and must not be optimized."""


class PlacementInfeasibleError(RuntimeError):
    """No feasible placement was found under the frozen guardrails."""


@dataclass(frozen=True)
class ResourceVector:
    """Additive placement resources, all measured over one fixed window."""

    allocated_capacity_blocks: float = 0.0
    wss_blocks: float = 0.0
    write_blocks: float = 0.0

    def __add__(self, other: "ResourceVector") -> "ResourceVector":
        return ResourceVector(
            self.allocated_capacity_blocks + other.allocated_capacity_blocks,
            self.wss_blocks + other.wss_blocks,
            self.write_blocks + other.write_blocks,
        )

    def __sub__(self, other: "ResourceVector") -> "ResourceVector":
        return ResourceVector(
            self.allocated_capacity_blocks - other.allocated_capacity_blocks,
            self.wss_blocks - other.wss_blocks,
            self.write_blocks - other.write_blocks,
        )

    def scale(self, factor: float) -> "ResourceVector":
        return ResourceVector(
            self.allocated_capacity_blocks * factor,
            self.wss_blocks * factor,
            self.write_blocks * factor,
        )

    def as_tuple(self) -> Tuple[float, float, float]:
        return (
            self.allocated_capacity_blocks,
            self.wss_blocks,
            self.write_blocks,
        )

    def to_dict(self) -> dict:
        return {
            "allocated_capacity_blocks": self.allocated_capacity_blocks,
            "wss_blocks": self.wss_blocks,
            "write_blocks": self.write_blocks,
        }


def segment_resources(segment: SegmentSpec) -> ResourceVector:
    if segment.profile is None:
        raise PlacementInputError(f"{segment.stable_id} is missing profile")
    return ResourceVector(
        float(segment.allocated_capacity_blocks),
        float(segment.profile.unique_vbas_est),
        float(segment.profile.write_blocks),
    )


def group_resources(segments: Iterable[SegmentSpec]) -> ResourceVector:
    total = ResourceVector()
    for segment in segments:
        total = total + segment_resources(segment)
    return total


@dataclass(frozen=True)
class BalanceGuardrails:
    """Maximum relative deviation from each device's proportional target."""

    epsilon_capacity: float
    epsilon_wss: float
    epsilon_write: float

    def __post_init__(self) -> None:
        for name, value in (
            ("epsilon_capacity", self.epsilon_capacity),
            ("epsilon_wss", self.epsilon_wss),
            ("epsilon_write", self.epsilon_write),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise PlacementInputError(
                    f"{name} must be finite and non-negative"
                )

    def as_vector(self) -> ResourceVector:
        return ResourceVector(
            self.epsilon_capacity,
            self.epsilon_wss,
            self.epsilon_write,
        )


@dataclass(frozen=True)
class PlacementProblem:
    """Immutable optimizer input and the common feasible set for all methods."""

    segments: Sequence[SegmentSpec]
    devices: Sequence[SSDDeviceSpec]
    guardrails: BalanceGuardrails

    def __post_init__(self) -> None:
        segments = tuple(self.segments)
        devices = tuple(self.devices)
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "devices", devices)
        if not segments:
            raise PlacementInputError("at least one segment is required")
        if not devices:
            raise PlacementInputError("at least one SSD is required")

        segment_ids = [segment.stable_id for segment in segments]
        duplicates = sorted(
            stable_id for stable_id, count in Counter(segment_ids).items()
            if count > 1
        )
        if duplicates:
            raise PlacementInputError(
                "duplicate segments: " + ", ".join(duplicates[:5])
            )
        device_ids = [device.ssd_id for device in devices]
        if len(set(device_ids)) != len(device_ids):
            raise PlacementInputError("duplicate SSD ids")

        total_writes = 0
        for segment in segments:
            if segment.allocated_capacity_blocks <= 0:
                raise PlacementInputError(
                    f"{segment.stable_id} has no allocated capacity"
                )
            if segment.profile is None:
                raise PlacementInputError(
                    f"{segment.stable_id} is missing profile"
                )
            wss = segment.profile.unique_vbas_est
            writes = segment.profile.write_blocks
            if wss < 0 or writes < 0:
                raise PlacementInputError(
                    f"{segment.stable_id} has negative WSS/write load"
                )
            if wss > segment.allocated_capacity_blocks:
                raise PlacementInputError(
                    f"{segment.stable_id} WSS exceeds allocated capacity"
                )
            total_writes += writes
        if total_writes <= 0:
            raise PlacementInputError("placement workload contains no host writes")

    @property
    def total_resources(self) -> ResourceVector:
        return group_resources(self.segments)

    def with_guardrails(
        self,
        guardrails: BalanceGuardrails,
    ) -> "PlacementProblem":
        """Reuse the same frozen pool/devices under another experiment bound."""
        return PlacementProblem(
            segments=self.segments,
            devices=self.devices,
            guardrails=guardrails,
        )


@dataclass(frozen=True)
class DeviceResourceBounds:
    target: ResourceVector
    lower: ResourceVector
    upper: ResourceVector


@dataclass(frozen=True)
class ConstraintViolation:
    code: str
    message: str
    ssd_id: int | None = None
    resource: str | None = None
    actual: float | None = None
    lower: float | None = None
    upper: float | None = None

    def to_dict(self) -> dict:
        return {
            key: value
            for key, value in {
                "code": self.code,
                "message": self.message,
                "ssd_id": self.ssd_id,
                "resource": self.resource,
                "actual": self.actual,
                "lower": self.lower,
                "upper": self.upper,
            }.items()
            if value is not None
        }


@dataclass(frozen=True)
class ConstraintReport:
    feasible: bool
    loads: Sequence[ResourceVector]
    bounds: Sequence[DeviceResourceBounds]
    relative_deviations: Sequence[ResourceVector]
    violations: Sequence[ConstraintViolation]


def bounds_for_problem(problem: PlacementProblem) -> Tuple[DeviceResourceBounds, ...]:
    total = problem.total_resources
    total_user_capacity = sum(
        device.user_capacity_blocks for device in problem.devices
    )
    eps = problem.guardrails.as_vector()
    bounds = []
    for device in problem.devices:
        weight = device.user_capacity_blocks / total_user_capacity
        target = total.scale(weight)
        lower = ResourceVector(
            max(
                0.0,
                target.allocated_capacity_blocks
                * (1.0 - eps.allocated_capacity_blocks),
            ),
            max(0.0, target.wss_blocks * (1.0 - eps.wss_blocks)),
            max(0.0, target.write_blocks * (1.0 - eps.write_blocks)),
        )
        upper = ResourceVector(
            min(
                target.allocated_capacity_blocks
                * (1.0 + eps.allocated_capacity_blocks),
                float(device.user_capacity_blocks),
            ),
            target.wss_blocks * (1.0 + eps.wss_blocks),
            target.write_blocks * (1.0 + eps.write_blocks),
        )
        bounds.append(DeviceResourceBounds(target, lower, upper))
    return tuple(bounds)


def _components(vector: ResourceVector) -> Tuple[Tuple[str, float], ...]:
    return (
        ("allocated_capacity_blocks", vector.allocated_capacity_blocks),
        ("wss_blocks", vector.wss_blocks),
        ("write_blocks", vector.write_blocks),
    )


def load_within_upper(load: ResourceVector, bounds: DeviceResourceBounds) -> bool:
    return all(
        actual <= upper + _TOL
        for (_, actual), (_, upper) in zip(
            _components(load),
            _components(bounds.upper),
        )
    )


def load_within_bounds(load: ResourceVector, bounds: DeviceResourceBounds) -> bool:
    return all(
        lower - _TOL <= actual <= upper + _TOL
        for (_, actual), (_, lower), (_, upper) in zip(
            _components(load),
            _components(bounds.lower),
            _components(bounds.upper),
        )
    )


def necessary_feasibility_violations(problem: PlacementProblem) -> Tuple[str, ...]:
    """Cheap necessary checks; an empty result does not prove feasibility."""
    messages = []
    if (
        problem.total_resources.allocated_capacity_blocks
        > sum(device.user_capacity_blocks for device in problem.devices) + _TOL
    ):
        messages.append("total allocated capacity exceeds total SSD user capacity")

    bounds = bounds_for_problem(problem)
    for segment in problem.segments:
        load = segment_resources(segment)
        if not any(load_within_upper(load, device_bounds) for device_bounds in bounds):
            messages.append(
                f"{segment.stable_id} exceeds every SSD's per-resource upper bound"
            )
    return tuple(messages)


def validate_groups(
    problem: PlacementProblem,
    groups: Sequence[Sequence[SegmentSpec]],
    *,
    check_lower: bool = True,
    require_complete: bool = True,
) -> ConstraintReport:
    bounds = bounds_for_problem(problem)
    violations = []
    if len(groups) != len(problem.devices):
        violations.append(ConstraintViolation(
            "ssd_count_mismatch",
            f"expected {len(problem.devices)} SSD groups, got {len(groups)}",
        ))
        return ConstraintReport(False, (), bounds, (), tuple(violations))

    if require_complete:
        expected = Counter(segment.stable_id for segment in problem.segments)
        actual = Counter(segment.stable_id for group in groups for segment in group)
        missing = sorted((expected - actual).elements())
        extra = sorted((actual - expected).elements())
        if missing:
            violations.append(ConstraintViolation(
                "missing_segments",
                "missing segments: " + ", ".join(missing[:5]),
            ))
        if extra:
            violations.append(ConstraintViolation(
                "duplicate_or_unknown_segments",
                "duplicate/unknown segments: " + ", ".join(extra[:5]),
            ))

    loads = tuple(group_resources(group) for group in groups)
    deviations = []
    for device, load, device_bounds in zip(problem.devices, loads, bounds):
        target_values = device_bounds.target.as_tuple()
        deviations.append(ResourceVector(*(
            actual / target - 1.0 if target > 0 else 0.0
            for actual, target in zip(load.as_tuple(), target_values)
        )))
        for (resource, actual), (_, lower), (_, upper) in zip(
            _components(load),
            _components(device_bounds.lower),
            _components(device_bounds.upper),
        ):
            if actual > upper + _TOL:
                violations.append(ConstraintViolation(
                    "upper_bound",
                    f"SSD {device.ssd_id} {resource} exceeds upper bound",
                    device.ssd_id,
                    resource,
                    actual,
                    lower,
                    upper,
                ))
            elif check_lower and actual < lower - _TOL:
                violations.append(ConstraintViolation(
                    "lower_bound",
                    f"SSD {device.ssd_id} {resource} is below lower bound",
                    device.ssd_id,
                    resource,
                    actual,
                    lower,
                    upper,
                ))

    return ConstraintReport(
        feasible=not violations,
        loads=loads,
        bounds=bounds,
        relative_deviations=tuple(deviations),
        violations=tuple(violations),
    )


__all__ = [
    "BalanceGuardrails",
    "ConstraintReport",
    "ConstraintViolation",
    "DeviceResourceBounds",
    "PlacementInfeasibleError",
    "PlacementInputError",
    "PlacementProblem",
    "ResourceVector",
    "bounds_for_problem",
    "group_resources",
    "load_within_bounds",
    "load_within_upper",
    "necessary_feasibility_violations",
    "segment_resources",
    "validate_groups",
]
