"""
Core quantum operators and commutator algebra.

Key formulas (see docs/math-reference.md -> core/operators.py):
- Canonical commutation relation: [x_hat, p_hat] = i*hbar
- General commutator algebra: [A, B] = AB - BA
- Generalized uncertainty principle: Delta_A * Delta_B >= |<[A, B]>| / 2

This module works with operators represented as matrices (e.g. from a
finite-difference or basis-set discretization) so that the same functions
apply across analytic and numerical modules.
"""
import numpy as np


def commutator(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return the commutator [A, B] = A @ B - B @ A for two matrix operators."""
    return A @ B - B @ A


def is_hermitian(A: np.ndarray, atol: float = 1e-10) -> bool:
    """Return True if matrix `A` is Hermitian (A == A^dagger) to within `atol`."""
    return np.allclose(A, A.conj().T, atol=atol)


def momentum_operator_matrix(x_grid: np.ndarray, hbar: float) -> np.ndarray:
    """
    Build a finite-difference matrix representation of p_hat = -i*hbar d/dx
    on a uniform position-space grid `x_grid`, using a central-difference
    stencil with one-sided differences at the boundaries.

    The one-sided boundary rows make the matrix slightly non-Hermitian; it is
    exact in the interior, so use it on states that vanish near the edges.
    """
    n = len(x_grid)
    dx = x_grid[1] - x_grid[0]
    D = (np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) / (2 * dx)
    D[0, :2] = [-1 / dx, 1 / dx]
    D[-1, -2:] = [-1 / dx, 1 / dx]
    return -1j * hbar * D


def position_operator_matrix(x_grid: np.ndarray) -> np.ndarray:
    """Diagonal matrix representation of x_hat on a position-space grid."""
    return np.diag(np.asarray(x_grid, dtype=float))


def uncertainty(psi: np.ndarray, A: np.ndarray, dx: float) -> float:
    """
    Standard deviation Delta_A = sqrt(<A^2> - <A>^2) of a Hermitian operator
    matrix `A` in the discretized state `psi` (assumed normalized).
    """
    Apsi = A @ psi
    mean = np.real(np.sum(np.conj(psi) * Apsi) * dx)
    mean_sq = np.real(np.sum(np.conj(Apsi) * Apsi) * dx)
    return float(np.sqrt(max(mean_sq - mean ** 2, 0.0)))
