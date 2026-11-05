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
    return (n**2 * np.pi**2 * hbar**2) / (2 * mass * length**2)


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
    return (length**2 / 3) * (1 - 3 / (2 * n**2 * np.pi**2))


def expectation_p(n: int) -> float:
    """<p> for any stationary state psi_n -- always 0 (psi_n is real)."""
    return 0.0


def expectation_p_squared(n: int, length: float, hbar: float = HBAR) -> float:
    """<p^2> = (n pi hbar / L)^2 for psi_n, i.e. 2 m E_n."""
    return (n * np.pi * hbar / length) ** 2


def matrix_element(observable: str, m: int, n: int, length: float, hbar: float = HBAR) -> complex:
    """
    <m|A|n> in the energy eigenbasis, for A in {"x", "x2", "p", "p2"}.

    Off-diagonal elements (m != n) on [0, L]:
        x_mn   = -8 L m n / (pi^2 (m^2 - n^2)^2)          if m + n odd, else 0
        x2_mn  = (-1)^(m+n) 8 L^2 m n / (pi^2 (m^2 - n^2)^2)
        p_mn   = -4 i hbar m n / (L (m^2 - n^2))          if m + n odd, else 0
        p2_mn  = 0  (p^2 = 2 m H is diagonal)
    """
    if m < 1 or n < 1:
        raise ValueError("quantum numbers must be >= 1")
    if m == n:
        return {
            "x": length / 2,
            "x2": expectation_x_squared(n, length),
            "p": 0.0,
            "p2": expectation_p_squared(n, length, hbar),
        }[observable]
    odd = (m + n) % 2 == 1
    d = m**2 - n**2
    if observable == "x":
        return -8 * length * m * n / (np.pi**2 * d**2) if odd else 0.0
    if observable == "x2":
        return (-1) ** (m + n) * 8 * length**2 * m * n / (np.pi**2 * d**2)
    if observable == "p":
        return -4j * hbar * m * n / (length * d) if odd else 0.0
    if observable == "p2":
        return 0.0
    raise ValueError(f"unknown observable {observable!r}; use 'x', 'x2', 'p' or 'p2'")


def superposition_expectation(
    observable: str,
    t: float | np.ndarray,
    coeffs: dict,
    length: float,
    mass: float,
    hbar: float = HBAR,
) -> float | np.ndarray:
    """
    <A>(t) for the superposition built by `superposition` (same `coeffs`),
    A in {"x", "x2", "p", "p2"}:

        <A>(t) = sum_mn c_m* c_n A_mn exp(i (E_m - E_n) t / hbar)

    Exact (no grid). Works for scalar or array `t`. Assumes sum |c_n|^2 = 1.
    """
    t = np.asarray(t, dtype=float)
    total = np.zeros_like(t, dtype=complex)
    for m, c_m in coeffs.items():
        E_m = energy(m, length, mass, hbar)
        for n, c_n in coeffs.items():
            E_n = energy(n, length, mass, hbar)
            A_mn = matrix_element(observable, m, n, length, hbar)
            total += np.conj(c_m) * c_n * A_mn * np.exp(1j * (E_m - E_n) * t / hbar)
    result = np.real(total)
    return float(result) if result.ndim == 0 else result


def revival_time(length: float, mass: float, hbar: float = HBAR) -> float:
    """
    Quantum revival time T_rev = 4 m L^2 / (pi hbar) = 2 pi hbar / E_1.
    Every superposition returns exactly to its initial state after T_rev,
    because all E_n / E_1 = n^2 are integers.
    """
    return 4 * mass * length**2 / (np.pi * hbar)
