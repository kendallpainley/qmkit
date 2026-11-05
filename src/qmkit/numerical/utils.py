"""
Shared numerical helpers: grid construction, root-finding wrappers, and eigensolver convenience functions used across numerical/ modules.

Grid convention for bound-state solvers: the grid holds *interior* points
only, and psi is taken to vanish one grid step beyond each end (Dirichlet
boundary conditions). `interior_grid` builds such a grid for a box [a, b].
"""

from collections.abc import Callable

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from qmkit.config import ROOT_FINDER_TOLERANCE


def uniform_grid(x_min: float, x_max: float, n_points: int) -> tuple[np.ndarray, float]:
    """Uniform grid including both endpoints; returns (x, dx)."""
    x = np.linspace(x_min, x_max, n_points)
    return x, x[1] - x[0]


def interior_grid(x_min: float, x_max: float, n_points: int) -> tuple[np.ndarray, float]:
    """
    `n_points` interior points of [x_min, x_max] (endpoints excluded), so that
    psi(x_min) = psi(x_max) = 0 is imposed exactly by the solvers. Returns (x, dx).
    """
    dx = (x_max - x_min) / (n_points + 1)
    x = x_min + dx * np.arange(1, n_points + 1)
    return x, dx


def momentum_grid(x: np.ndarray, hbar: float) -> np.ndarray:
    """
    Momentum values p = hbar * k matching `np.fft.fft` ordering for a uniform
    position grid `x` (so p[j] pairs with the j-th FFT coefficient).
    """
    dx = x[1] - x[0]
    return hbar * 2 * np.pi * np.fft.fftfreq(len(x), d=dx)


def grid_spacing(x: np.ndarray) -> float:
    """Return dx for a uniform grid, raising ValueError if the grid is not uniform."""
    dxs = np.diff(x)
    if not np.allclose(dxs, dxs[0], rtol=1e-8, atol=0):
        raise ValueError("grid must be uniformly spaced")
    return float(dxs[0])


def find_roots(
    f: Callable[[float], float],
    a: float,
    b: float,
    n_samples: int = 1000,
    tol: float = ROOT_FINDER_TOLERANCE,
    reject_poles: bool = True,
) -> np.ndarray:
    """
    Locate all roots of a scalar function on [a, b]: sample `f` on a uniform
    grid, then refine every sign change with Brent's method.

    Sign changes caused by poles (where |f| blows up instead of passing
    through zero) are discarded unless `reject_poles` is False -- pass False
    when f has jump discontinuities that should count as roots (e.g. the
    edges of a rectangular barrier). Roots closer together than the sampling
    spacing can be missed -- increase `n_samples` if in doubt.
    """
    xs = np.linspace(a, b, n_samples)
    fs = np.array([f(x) for x in xs])
    roots = []
    for x0, x1, f0, f1 in zip(xs[:-1], xs[1:], fs[:-1], fs[1:]):
        if f0 == 0:
            roots.append(x0)
        elif f0 * f1 < 0:
            r = brentq(f, x0, x1, xtol=tol * max(1.0, abs(x0)))
            # a genuine root has |f| small compared with the bracketing values
            if not reject_poles or abs(f(r)) <= 1e-6 * max(abs(f0), abs(f1)) + 1e-300:
                roots.append(r)
    if fs[-1] == 0:
        roots.append(xs[-1])
    return np.array(roots)


def eigensolve(
    H: np.ndarray,
    n_states: int | None = None,
    dx: float | None = None,
    overlap: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lowest `n_states` eigenpairs of a Hermitian matrix, in the layout every
    qmkit solver returns: (energies ascending, states with one state per
    row, shape (n_states, dim)).

    With `dx` the states are grid wavefunctions, normalized so
    sum |psi|^2 dx = 1 with the sign convention of `normalize_columns`;
    without it they are unit vectors of basis coefficients. `overlap` (S)
    solves the generalized problem H c = E S c for non-orthogonal bases.
    """
    dim = H.shape[0]
    n_states = dim if n_states is None else n_states
    if not 1 <= n_states <= dim:
        raise ValueError(f"n_states must be between 1 and {dim}")
    energies, vecs = eigh(H, overlap, subset_by_index=(0, n_states - 1))
    states = vecs.T
    if dx is not None:
        states = normalize_columns(states, dx)
    return energies, states


def normalize_columns(states: np.ndarray, dx: float) -> np.ndarray:
    """
    Normalize each row of `states` (shape (n_states, n_points)) so that
    sum |psi|^2 dx = 1, and fix the overall sign so the first significant
    lobe of each state is positive. Returns a new array.
    """
    states = np.array(states, dtype=float if np.isrealobj(states) else complex)
    for i, psi in enumerate(states):
        psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * dx)
        idx = np.argmax(np.abs(psi) > 1e-3 * np.max(np.abs(psi)))
        if np.real(psi[idx]) < 0:
            psi = -psi
        states[i] = psi
    return states
