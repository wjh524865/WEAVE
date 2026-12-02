"""Shared SciPy/HiGHS solver imports and a small integer preflight."""
from __future__ import annotations

import platform
import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_array, coo_matrix, vstack

def solver_runtime_identity() -> dict[str, str]:
    """Describe the loaded solver without claiming a successful solve."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "solver": "scipy.optimize.milp/bundled-HiGHS",
        "callback_abi": "native_ctypes",
    }


def verify_solver_runtime() -> dict[str, str]:
    """Run a real binary optimization before an expensive replay is allowed."""
    result = milp(
        np.array([-1.0]),
        integrality=np.array([1]),
        bounds=Bounds([0.0], [1.0]),
        options={"time_limit": 5.0},
    )
    if (
        not result.success
        or result.x is None
        or not np.allclose(result.x, [1.0], rtol=0, atol=1e-9)
    ):
        raise RuntimeError(f"tiny integer solve failed: {result.message}")
    return {**solver_runtime_identity(), "preflight": "integer_optimum_verified"}


__all__ = [
    "Bounds",
    "LinearConstraint",
    "coo_array",
    "coo_matrix",
    "vstack",
    "linprog",
    "milp",
    "solver_runtime_identity",
    "verify_solver_runtime",
]
