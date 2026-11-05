"""
Variational principle: minimize <psi|H|psi> / <psi|psi> over trial wavefunction parameters; Rayleigh-Ritz basis-expansion method.

E[psi] >= E_0 for any trial state, with equality only at the ground state.
Kinetic energy is evaluated as (hbar^2/2m) integral |psi'|^2 dx (integration
by parts), so trial and basis functions must vanish at the grid edges.
"""

from collections.abc import Callable

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from qmkit.constants import HBAR
from qmkit.numerical.utils import grid_spacing


def energy_functional(
    psi: np.ndarray, x: np.ndarray, V: np.ndarray, mass: float, hbar: float = HBAR
) -> float:
    """Rayleigh quotient <psi|H|psi> / <psi|psi> for a trial function sampled on `x`."""
    dx = grid_spacing(x)
    dpsi = np.gradient(psi, dx)
    kinetic = hbar**2 / (2 * mass) * np.sum(np.abs(dpsi) ** 2)
    potential = np.sum(np.asarray(V) * np.abs(psi) ** 2)
    return float((kinetic + potential) / np.sum(np.abs(psi) ** 2))


def optimize(
    trial: Callable[..., np.ndarray],
    initial_params: list[float],
    x: np.ndarray,
    V: np.ndarray,
    mass: float,
    hbar: float = HBAR,
) -> tuple[float, np.ndarray]:
    """
    Minimize E(params) for a trial family `trial(x, *params)`.
    Returns (minimum energy -- an upper bound on E_0, optimal params).
    """

    def E(params):
        return energy_functional(trial(x, *params), x, V, mass, hbar)

    result = minimize(
        E,
        np.asarray(initial_params, dtype=float),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 10000},
    )
    return float(result.fun), result.x


def rayleigh_ritz(
    basis: np.ndarray, x: np.ndarray, V: np.ndarray, mass: float, hbar: float = HBAR
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve H c = E S c in the span of `basis` (shape (n_basis, n_points),
    need not be orthogonal). Returns (energies, states): every energy is an
    upper bound on the corresponding exact level (Hylleraas-Undheim), and
    states are the optimal combinations sampled on `x`.
    """
    dx = grid_spacing(x)
    basis = np.asarray(basis)
    dbasis = np.gradient(basis, dx, axis=1)
    S = np.conj(basis) @ basis.T * dx
    T = hbar**2 / (2 * mass) * (np.conj(dbasis) @ dbasis.T) * dx
    U = (np.conj(basis) * V) @ basis.T * dx
    energies, coeffs = eigh(T + U, S)
    return energies, coeffs.T @ basis
