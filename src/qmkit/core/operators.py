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

    TODO: implement. See docs/math-reference.md -> numerical/finite_difference.py
    for the analogous second-derivative construction to mirror.
    """
    raise NotImplementedError("TODO: implement finite-difference momentum operator")
