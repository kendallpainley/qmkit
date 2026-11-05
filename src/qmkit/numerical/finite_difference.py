"""
Discretized Hamiltonian via a central-difference second derivative; tridiagonal matrix construction and eigenvalue solve.

Key formulas (see docs/math-reference.md for full derivations):
- d^2 psi/dx^2 ~= (psi[i+1] - 2 psi[i] + psi[i-1]) / dx^2

H_ij = (hbar^2 / (m dx^2) + V_i) on the diagonal, -hbar^2 / (2 m dx^2) on
the off-diagonals. The grid holds interior points only: psi vanishes one
step beyond each end (see `qmkit.numerical.utils.interior_grid`).
Eigenvalues converge to the continuum ones as O(dx^2).
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

from qmkit.constants import HBAR
from qmkit.numerical.utils import grid_spacing, normalize_columns
from qmkit.potentials.custom import validate_potential


def hamiltonian_diagonals(
    x: np.ndarray, V: np.ndarray, mass: float, hbar: float = HBAR
) -> tuple[np.ndarray, np.ndarray]:
    """Return (diagonal, off_diagonal) of the tridiagonal finite-difference Hamiltonian."""
    dx = grid_spacing(x)
    V = validate_potential(x, V)
    t = hbar ** 2 / (2 * mass * dx ** 2)
    diag = 2 * t + V
    off = -t * np.ones(len(x) - 1)
    return diag, off


def hamiltonian(x: np.ndarray, V: np.ndarray, mass: float, hbar: float = HBAR) -> np.ndarray:
    """Dense finite-difference Hamiltonian matrix (for use with other matrix-based tools)."""
    diag, off = hamiltonian_diagonals(x, V, mass, hbar)
    return np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)


def solve(
    x: np.ndarray, V: np.ndarray, mass: float, n_states: int = 10, hbar: float = HBAR
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lowest `n_states` eigenpairs of H = -hbar^2/2m d^2/dx^2 + V(x) on grid `x`.

    Returns (energies, states): energies has shape (n_states,), states has
    shape (n_states, len(x)) with each row normalized so sum |psi|^2 dx = 1.
    """
    if not 1 <= n_states <= len(x):
        raise ValueError("n_states must be between 1 and len(x)")
    diag, off = hamiltonian_diagonals(x, V, mass, hbar)
    energies, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    return energies, normalize_columns(vecs.T, grid_spacing(x))
