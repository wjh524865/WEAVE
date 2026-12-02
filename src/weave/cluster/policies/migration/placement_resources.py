"""Exact integer resource primitives shared by migration backends."""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np


def integer_balance_bounds(
    values: np.ndarray,
    device_count: int,
    tolerance: float,
) -> tuple[int, int]:
    """Return exact inclusive integer bounds around the per-device mean."""

    if type(device_count) is not int or device_count <= 0:
        raise ValueError("device_count must be a positive integer")
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("resource tolerance must be in [0, 1)")
    mean = Fraction(sum(int(value) for value in values), device_count)
    deviation = Fraction(str(tolerance))
    return math.ceil(mean * (1 - deviation)), math.floor(mean * (1 + deviation))


def interval_violation(value: int, lower: int, upper: int) -> int:
    """Distance outside one inclusive integer interval."""

    return max(0, lower - int(value)) + max(0, int(value) - upper)


__all__ = ["integer_balance_bounds", "interval_violation"]
