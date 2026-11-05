"""
Analytic solutions for the 1D infinite square well (particle in a box).

TISE: -(hbar^2 / 2m) d^2 psi/dx^2 = E psi,  with psi(0) = psi(L) = 0

Eigenfunctions: psi_n(x) = sqrt(2/L) * sin(n * pi * x / L)
Eigenvalues:    E_n = n^2 * pi^2 * hbar^2 / (2 * m * L^2)

See docs/math-reference.md -> analytic/infinite_well.py for the full
derivation notes this module implements.
"""
import numpy as np

from qmkit.constants import HBAR


def energy(n: int, length: float, mass: float, hbar: float = HBAR) -> float:
    """Energy eigenvalue E_n for quantum number n (n = 1, 2, 3, ...)."""
    if n < 1:
        raise ValueError("n must be a positive integer (n >= 1)")
    return (n ** 2 * np.pi ** 2 * hbar ** 2) / (2 * mass * length ** 2)


def wavefunction(x: np.ndarray, n: int, length: float) -> np.ndarray:
    """Eigenfunction psi_n(x) on [0, length]; returns 0 outside the well."""
    psi = np.sqrt(2 / length) * np.sin(n * np.pi * x / length)
    return np.where((x >= 0) & (x <= length), psi, 0.0)


def superposition(
    x: np.ndarray, t: float, coeffs: dict, length: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Time-dependent superposition state:

        Psi(x, t) = sum_n c_n * psi_n(x) * exp(-i * E_n * t / hbar)

    `coeffs` maps quantum number n -> complex coefficient c_n. Coefficients
    are used as given (not re-normalized) -- the caller is responsible for
    supplying a normalized set, i.e. sum |c_n|^2 = 1.
    """
    psi_t = np.zeros_like(x, dtype=complex)
    for n, c_n in coeffs.items():
        E_n = energy(n, length, mass, hbar)
        psi_t += c_n * wavefunction(x, n, length) * np.exp(-1j * E_n * t / hbar)
    return psi_t


def expectation_x(length: float) -> float:
    """<x> for any stationary state psi_n -- always L/2 by symmetry."""
    return length / 2


def expectation_x_squared(n: int, length: float) -> float:
    """<x^2> for the stationary state psi_n (standard textbook result)."""
    return (length ** 2 / 3) * (1 - 3 / (2 * n ** 2 * np.pi ** 2))
