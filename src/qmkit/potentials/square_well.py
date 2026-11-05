"""
Infinite and finite square well potential functions.
"""
import numpy as np


def infinite_well(x: np.ndarray, length: float) -> np.ndarray:
    """
    Infinite square well of width `length` on [0, length].

    Returns 0 inside the well and np.inf outside. This is for reference /
    plotting only -- solvers should apply the psi(0) = psi(length) = 0
    boundary condition directly rather than evaluating this array.
    """
    return np.where((x >= 0) & (x <= length), 0.0, np.inf)


def finite_well(x: np.ndarray, length: float, depth: float) -> np.ndarray:
    """
    Finite square well: -depth inside [0, length], 0 outside.

    TODO: implement. Confirm sign convention against
    docs/math-reference.md -> analytic/finite_well.py.
    """
    raise NotImplementedError("TODO: implement finite well potential")
