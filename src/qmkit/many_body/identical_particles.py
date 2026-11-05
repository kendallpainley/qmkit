"""
Symmetrization/antisymmetrization of multi-particle wavefunctions; Slater determinants for fermions.

Two-particle wavefunctions on a 1D grid are 2D arrays Psi[i, j] = Psi(x_i, x_j).
For orthonormal single-particle states a != b,

    Psi_+-(x1, x2) = [psi_a(x1) psi_b(x2) +- psi_b(x1) psi_a(x2)] / sqrt(2)

and the exchange term shifts the mean square separation:

    <(x1 - x2)^2>_+- = <x^2>_a + <x^2>_b - 2 <x>_a <x>_b -+ 2 |<x>_ab|^2

so bosons bunch together and fermions are pushed apart.
"""

from collections.abc import Callable
from math import factorial

import numpy as np

KINDS = ("distinguishable", "boson", "fermion")


def two_particle_state(psi_a: np.ndarray, psi_b: np.ndarray, kind: str = "fermion") -> np.ndarray:
    """
    Psi(x1, x2) for particles in states a and b: a plain product for
    distinguishable particles, otherwise the (anti)symmetrized combination.
    For bosons with a == b the product itself is already symmetric and is
    returned unchanged. Fermions with a == b vanish identically (Pauli).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    psi_a, psi_b = np.asarray(psi_a), np.asarray(psi_b)
    direct = np.outer(psi_a, psi_b)
    if kind == "distinguishable":
        return direct
    exchanged = np.outer(psi_b, psi_a)
    if kind == "boson":
        if np.allclose(psi_a, psi_b):
            return direct
        return (direct + exchanged) / np.sqrt(2)
    return (direct - exchanged) / np.sqrt(2)


def mean_square_separation(Psi: np.ndarray, x: np.ndarray, dx: float) -> float:
    """<(x1 - x2)^2> for a normalized two-particle wavefunction on grid x."""
    sep2 = np.subtract.outer(x, x) ** 2
    return float(np.sum(sep2 * np.abs(Psi) ** 2) * dx * dx)


def exchange_integral(psi_a: np.ndarray, psi_b: np.ndarray, x: np.ndarray, dx: float) -> complex:
    """<x>_ab = integral psi_a*(x) x psi_b(x) dx, the overlap controlling the exchange force."""
    return complex(np.sum(np.conj(psi_a) * x * psi_b) * dx)


def slater_determinant(
    orbitals: list[Callable[[float], complex]], positions: np.ndarray
) -> complex:
    """
    N-fermion amplitude Psi(x_1..x_N) = det[phi_i(x_j)] / sqrt(N!) for N
    single-particle orbital functions evaluated at N particle coordinates.
    Swapping any two positions flips the sign; two equal positions give 0.
    """
    positions = np.asarray(positions)
    N = len(orbitals)
    if len(positions) != N:
        raise ValueError("need exactly one position per orbital")
    M = np.array([[phi(xj) for xj in positions] for phi in orbitals])
    return complex(np.linalg.det(M) / np.sqrt(factorial(N)))


def is_symmetric(Psi: np.ndarray, atol: float = 1e-10) -> bool:
    """True if Psi(x1, x2) = Psi(x2, x1)."""
    return bool(np.allclose(Psi, Psi.T, atol=atol))


def is_antisymmetric(Psi: np.ndarray, atol: float = 1e-10) -> bool:
    """True if Psi(x1, x2) = -Psi(x2, x1)."""
    return bool(np.allclose(Psi, -Psi.T, atol=atol))
