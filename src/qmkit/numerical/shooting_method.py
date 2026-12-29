"""
Shooting method with Numerov integration for locating bound-state energies numerically.

The TISE is written psi'' = -k^2(x) psi with k^2 = 2m(E - V)/hbar^2 and
integrated outward with Numerov's O(h^4) scheme:

    psi[n+1](1 + h^2 k2[n+1]/12) = 2 psi[n](1 - 5 h^2 k2[n]/12) - psi[n-1](1 + h^2 k2[n-1]/12)

A trial energy is an eigenvalue when the integrated solution also vanishes
one step beyond the far end of the grid. Same grid convention as
`finite_difference`: interior points only, psi = 0 just outside each end.

`solve` integrates the *ratio* of neighbouring values instead of psi itself
(Johnson's renormalized Numerov method). With f = 1 + h^2 k2/12 and y = f psi,
the scheme becomes

    y[n+1] = U[n] y[n] - y[n-1],   U = 12/f - 10,
    R[n] = y[n+1] / y[n] = U[n] - 1/R[n-1]

which cannot overflow, however wide the forbidden regions are. Each negative
R is a node of psi, and the number of nodes at a trial energy equals the
number of levels below it, so every level can be bracketed by counting.
"""

import warnings

import numpy as np

from qmkit.constants import HBAR
from qmkit.numerical.utils import grid_spacing, normalize_columns
from qmkit.potentials.custom import validate_potential

_TINY = 1e-300  # stands in for a ratio that is exactly zero


def numerov(k2: np.ndarray, h: float, psi0: float, psi1: float) -> np.ndarray:
    """
    Integrate psi'' = -k2(x) psi on a uniform grid with step `h`, given the
    first two values psi0, psi1. Returns psi at every grid point of `k2`.

    psi grows exponentially through forbidden regions (k2 < 0) and can
    overflow on very wide ones; `solve` and `mismatch` are not affected.
    """
    f = 1 + h**2 * np.asarray(k2) / 12
    psi = np.empty(len(f))
    psi[0], psi[1] = psi0, psi1
    for n in range(1, len(f) - 1):
        psi[n + 1] = ((12 - 10 * f[n]) * psi[n] - f[n - 1] * psi[n - 1]) / f[n + 1]
    return psi


def _numerov_f(energy: float, V: np.ndarray, dx: float, mass: float, hbar: float) -> np.ndarray:
    """f = 1 + h^2 k2 / 12, which must stay positive for the scheme to be valid."""
    f = 1 + dx**2 * 2 * mass * (energy - V) / (12 * hbar**2)
    if f.min() <= 0:
        raise ValueError(
            "grid too coarse for this potential: Numerov needs dx^2 < 6 hbar^2 / (m (V - E)) "
            "everywhere; use more points or cap V at a lower value"
        )
    return f


def _ratios(U: np.ndarray) -> np.ndarray:
    """R[n] = y[n+1] / y[n] for a solution that vanishes just before the first point."""
    ratios = []
    inverse = 0.0
    for u in U.tolist():
        r = u - inverse
        if r == 0:
            r = _TINY
        ratios.append(r)
        inverse = 1 / r
    return np.array(ratios)


def _count_levels_below(energy: float, V: np.ndarray, dx: float, mass: float, hbar: float) -> int:
    """Number of eigenvalues below `energy`, from the nodes of the trial solution."""
    U = 12 / _numerov_f(energy, V, dx, mass, hbar) - 10
    return int(np.count_nonzero(_ratios(U) < 0))


def _eigenstate(energy: float, V: np.ndarray, dx: float, mass: float, hbar: float) -> np.ndarray:
    """
    Integrate inward from both ends and join where the two halves fit best,
    so neither is integrated through a forbidden region where the
    exponentially growing solution would swamp it.
    """
    f = _numerov_f(energy, V, dx, mass, hbar)
    U = 12 / f - 10
    left = _ratios(U)  # y[n+1] / y[n], from the left edge
    right = _ratios(U[::-1])[::-1]  # y[n-1] / y[n], from the right edge
    # Joining at point n leaves the recurrence unsatisfied only there, by
    # U[n] - y[n-1]/y[n] - y[n+1]/y[n] (relative to y[n]).
    residual = U.copy()
    residual[1:] -= 1 / left[:-1]
    residual[:-1] -= 1 / right[1:]
    match = int(np.argmin(np.abs(residual)))

    y = np.ones(len(V))
    y[:match] = np.cumprod(1 / left[:match][::-1])[::-1]
    y[match + 1 :] = np.cumprod(1 / right[match + 1 :])
    return y / f


def mismatch(energy: float, x: np.ndarray, V: np.ndarray, mass: float, hbar: float = HBAR) -> float:
    """
    psi just beyond the far end of the grid for a trial energy, relative to
    the largest |psi| on the way there. Zero exactly at the eigenvalues;
    changes sign across each one.
    """
    dx = grid_spacing(x)
    V = np.asarray(V, dtype=float)
    f = _numerov_f(energy, np.append(V, V[-1]), dx, mass, hbar)
    R = _ratios(12 / f[:-1] - 10)
    # log|psi| at the grid points and at the far boundary, starting from y = 1
    log_psi = np.concatenate(([0.0], np.cumsum(np.log(np.abs(R))))) - np.log(f)
    sign = -1.0 if np.count_nonzero(R < 0) % 2 else 1.0
    return float(sign * np.exp(log_psi[-1] - log_psi.max()))


def solve(
    x: np.ndarray,
    V: np.ndarray,
    mass: float,
    n_states: int = 5,
    hbar: float = HBAR,
    e_max: float | None = None,
    n_scan: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find up to `n_states` lowest energies below `e_max`, bisecting on the
    number of nodes: the n-th level (n = 0, 1, ...) is the energy at which
    the count of levels below goes from n to n + 1. Unlike a scan over trial
    energies, this cannot skip a level, however close the levels are.

    `e_max` defaults to max(V), which keeps bound states only; levels above
    it exist because of the walls at the grid ends. Pass np.inf to include
    them. A constant V has no levels below max(V), so there the default is
    np.inf (an infinite well).

    `n_scan` is no longer used and is accepted only for compatibility.

    Returns (energies, states) in the same layout as `finite_difference.solve`.
    Warns if two levels are too close to tell their wavefunctions apart.
    """
    V = validate_potential(x, V)
    dx = grid_spacing(x)
    if not 1 <= n_states <= len(V):
        raise ValueError("n_states must be between 1 and len(x)")
    v_min, v_max = V.min(), V.max()
    if e_max is None:
        e_max = v_max if v_max > v_min else np.inf

    def count(E):
        return _count_levels_below(E, V, dx, mass, hbar)

    if np.isinf(e_max):
        # V <= v_max, so its levels lie below those of a box with floor v_max
        step = (n_states * np.pi * hbar / (dx * (len(V) + 1))) ** 2 / (2 * mass)
        top = v_max + step
        while count(top) < n_states:
            step *= 2
            top = v_max + step
    else:
        top = float(e_max)
    n_found = min(n_states, count(top)) if top > v_min else 0

    energies = []
    lower = v_min
    for n in range(n_found):
        lo, hi = lower, top
        while True:
            mid = 0.5 * (lo + hi)
            if not lo < mid < hi:  # down to neighbouring floating-point numbers
                break
            if count(mid) > n:
                hi = mid
            else:
                lo = mid
        energies.append(hi)
        lower = lo
    energies = np.array(energies)

    states = np.array([_eigenstate(E, V, dx, mass, hbar) for E in energies]).reshape(
        n_found, len(V)
    )
    states = normalize_columns(states, dx)
    overlaps = np.abs(np.sum(states[1:] * states[:-1], axis=1)) * dx
    if np.any(overlaps > 1e-3):
        warnings.warn(
            "some levels are nearly degenerate and their wavefunctions could not be separated; "
            "the energies are reliable, but use finite_difference.solve for these states",
            RuntimeWarning,
            stacklevel=2,
        )
    return energies, states
