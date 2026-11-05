"""
Helper for building arbitrary user-defined potential functions on a grid, with validation utilities shared across numerical solvers.
"""

from collections.abc import Callable

import numpy as np


def validate_potential(x: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Check that `V` is a real, finite 1D array matching the grid `x`, and
    return it as a float array. Raises ValueError otherwise.

    Infinite walls should be imposed through boundary conditions (i.e. by
    choosing the grid extent), not as np.inf entries.
    """
    x = np.asarray(x)
    V = np.asarray(V)
    if x.ndim != 1:
        raise ValueError("grid x must be one-dimensional")
    if V.shape != x.shape:
        raise ValueError(f"potential shape {V.shape} does not match grid shape {x.shape}")
    if np.iscomplexobj(V):
        if np.any(np.imag(V) != 0):
            raise ValueError("potential must be real")
        V = np.real(V)
    if not np.all(np.isfinite(V)):
        raise ValueError("potential must be finite; impose infinite walls via the grid boundaries")
    return V.astype(float)


def from_function(func: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    """Evaluate a user-supplied potential `func(x)` on the grid and validate it."""
    x = np.asarray(x)
    V = np.broadcast_to(func(x), x.shape)
    return validate_potential(x, V)


def piecewise_constant(x: np.ndarray, edges: list[float], values: list[float]) -> np.ndarray:
    """
    Piecewise-constant potential: `values[i]` on [edges[i], edges[i+1]),
    for len(values) == len(edges) - 1. Zero outside [edges[0], edges[-1]).
    Handy for building barriers, steps, and multi-well structures.
    """
    if len(values) != len(edges) - 1:
        raise ValueError("need exactly len(edges) - 1 values")
    if np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be strictly increasing")
    x = np.asarray(x)
    V = np.zeros_like(x, dtype=float)
    for lo, hi, v in zip(edges[:-1], edges[1:], values):
        V[(x >= lo) & (x < hi)] = v
    return V
