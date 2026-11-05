"""
Core quantum operators and commutator algebra.

Key formulas (see docs/math-reference.md -> core/operators.py):
- Canonical commutation relation: [x_hat, p_hat] = i*hbar
- General commutator algebra: [A, B] = AB - BA, the Leibniz rule
  [AB, C] = A[B, C] + [A, C]B, and the Jacobi identity
- Generic ladder operators: [H, A] = lambda A means A shifts energies by lambda
- Generalized uncertainty principle: Delta_A * Delta_B >= |<[A, B]>| / 2

This module works with operators represented as matrices (e.g. from a
finite-difference or basis-set discretization) so that the same functions
apply across analytic and numerical modules.
"""

import numpy as np


def commutator(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return the commutator [A, B] = A @ B - B @ A for two matrix operators."""
    return A @ B - B @ A


def anticommutator(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return the anticommutator {A, B} = A @ B + B @ A."""
    return A @ B + B @ A


def leibniz_expansion(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Right-hand side of the Leibniz (product) rule [AB, C] = A[B, C] + [A, C]B.
    Useful for building commutators of products from simpler ones, e.g.
    [x^2, p] = x[x, p] + [x, p]x = 2 i hbar x.
    """
    return A @ commutator(B, C) + commutator(A, C) @ B


def jacobi_identity(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    [A, [B, C]] + [B, [C, A]] + [C, [A, B]], which is identically zero.
    Returns the matrix so callers can check how close to zero it is
    (a nonzero result signals a bug in how the operators were built).
    """
    return (
        commutator(A, commutator(B, C))
        + commutator(B, commutator(C, A))
        + commutator(C, commutator(A, B))
    )


def ladder_operator(coefficients: np.ndarray, raising: bool = False) -> np.ndarray:
    """
    Generic ladder operator on a truncated basis |0>, |1>, ..., |N-1>.

    Lowering (default): A|k> = coefficients[k-1] |k-1>, so `coefficients`
    has length N-1 and sits on the superdiagonal. raising=True returns the
    adjoint, A^dagger|k> = conj(coefficients[k]) |k+1>.

    Examples: oscillator a has coefficients sqrt(1..N-1); angular-momentum
    J_- in the |j, m> basis ordered by increasing m has
    hbar sqrt(j(j+1) - m(m+1)).
    """
    lowering = np.diag(np.asarray(coefficients, dtype=complex), 1)
    return lowering.conj().T if raising else lowering


def ladder_shift(H: np.ndarray, A: np.ndarray, atol: float = 1e-10) -> float:
    """
    Return the energy step lambda for which [H, A] = lambda A, i.e. A shifts
    every eigenvalue of H by lambda (negative for lowering operators).
    Raises ValueError if A is not a ladder operator for H.
    """
    C = commutator(H, A)
    norm_A = np.vdot(A, A).real
    if norm_A == 0:
        raise ValueError("A is the zero operator")
    lam = np.vdot(A, C) / norm_A  # least-squares fit of C = lam A
    if not np.allclose(C, lam * A, atol=atol * max(1.0, np.abs(C).max())):
        raise ValueError("[H, A] is not proportional to A; A is not a ladder operator for H")
    return float(np.real(lam))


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
    return float(np.sqrt(max(mean_sq - mean**2, 0.0)))
