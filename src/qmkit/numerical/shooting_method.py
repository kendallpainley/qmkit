"""
Shooting method with Numerov integration for locating bound-state energies numerically.

The TISE is written psi'' = -k^2(x) psi with k^2 = 2m(E - V)/hbar^2 and
integrated outward with Numerov's O(h^4) scheme:

    psi[n+1](1 + h^2 k2[n+1]/12) = 2 psi[n](1 - 5 h^2 k2[n]/12) - psi[n-1](1 + h^2 k2[n-1]/12)

A trial energy is an eigenvalue when the integrated solution also vanishes
one step beyond the far end of the grid. Same grid convention as
`finite_difference`: interior points only, psi = 0 just outside each end.
"""

import numpy as np
from scipy.optimize import brentq

from qmkit.config import ROOT_FINDER_TOLERANCE
from qmkit.constants import HBAR
from qmkit.numerical.utils import grid_spacing, normalize_columns
from qmkit.potentials.custom import validate_potential


def numerov(k2: np.ndarray, h: float, psi0: float, psi1: float) -> np.ndarray:
    """
    Integrate psi'' = -k2(x) psi on a uniform grid with step `h`, given the
    first two values psi0, psi1. Returns psi at every grid point of `k2`.
    """
    f = 1 + h**2 * np.asarray(k2) / 12
    psi = np.empty(len(f))
    psi[0], psi[1] = psi0, psi1
    for n in range(1, len(f) - 1):
        psi[n + 1] = ((12 - 10 * f[n]) * psi[n] - f[n - 1] * psi[n - 1]) / f[n + 1]
    return psi


def _k2(energy: float, V: np.ndarray, mass: float, hbar: float) -> np.ndarray:
    # pad with the boundary points where psi must vanish
    Vp = np.concatenate(([V[0]], V, [V[-1]]))
    return 2 * mass * (energy - Vp) / hbar**2


def _shoot(energy: float, V: np.ndarray, dx: float, mass: float, hbar: float) -> np.ndarray:
    return numerov(_k2(energy, V, mass, hbar), dx, 0.0, 1e-6)


def _eigenstate(energy: float, V: np.ndarray, dx: float, mass: float, hbar: float) -> np.ndarray:
    """
    Integrate inward from both ends and join at the rightmost classical
    turning point, so neither half is integrated through a forbidden region
    where the exponentially growing solution would swamp it.
    """
    k2 = _k2(energy, V, mass, hbar)
    left = numerov(k2, dx, 0.0, 1e-6)
    right = numerov(k2[::-1], dx, 0.0, 1e-6)[::-1]
    allowed = np.nonzero(k2 > 0)[0]
    match = allowed[-1] if len(allowed) else len(k2) // 2
    if right[match] != 0:
        right *= left[match] / right[match]
    return np.concatenate((left[:match], right[match:]))[1:-1]


def mismatch(energy: float, x: np.ndarray, V: np.ndarray, mass: float, hbar: float = HBAR) -> float:
    """
    psi at the far boundary for a trial energy, rescaled to keep it finite.
    Zero exactly at the eigenvalues; changes sign across each one.
    """
    psi = _shoot(energy, V, grid_spacing(x), mass, hbar)
    return psi[-1] / np.max(np.abs(psi))


def solve(
    x: np.ndarray,
    V: np.ndarray,
    mass: float,
    n_states: int = 5,
    hbar: float = HBAR,
    e_max: float | None = None,
    n_scan: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find up to `n_states` lowest bound-state energies by scanning trial
    energies from min(V) to `e_max` (default max(V)) for sign changes of the
    boundary mismatch, then refining each with Brent's method.

    Returns (energies, states) in the same layout as `finite_difference.solve`.
    """
    V = validate_potential(x, V)
    dx = grid_spacing(x)
    if e_max is None:
        e_max = V.max()
    trial = np.linspace(V.min(), e_max, n_scan)
    m = np.array([mismatch(E, x, V, mass, hbar) for E in trial])

    energies = []
    for E0, E1, m0, m1 in zip(trial[:-1], trial[1:], m[:-1], m[1:]):
        if m0 * m1 < 0:
            energies.append(
                brentq(
                    mismatch,
                    E0,
                    E1,
                    args=(x, V, mass, hbar),
                    xtol=ROOT_FINDER_TOLERANCE * max(abs(E0), abs(E1), 1e-300),
                )
            )
            if len(energies) == n_states:
                break
    energies = np.array(energies)
    states = np.array([_eigenstate(E, V, dx, mass, hbar) for E in energies]).reshape(
        len(energies), len(x)
    )
    return energies, normalize_columns(states, dx)
