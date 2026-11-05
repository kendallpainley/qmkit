"""
Angular momentum operators and commutators, ladder operators, Pauli matrices / spin-1/2, and Clebsch-Gordan addition of angular momentum.

Key formulas (see docs/math-reference.md for full derivations):
- [L_i, L_j] = i*hbar*epsilon_ijk*L_k
- L^2|l,m> = hbar^2 l(l+1) |l,m>

Matrices for angular momentum j act on the (2j+1)-dimensional basis
|j, m> ordered m = j, j-1, ..., -j (so spin up is index 0 for j = 1/2).
"""

import numpy as np
from sympy import Rational
from sympy.physics.quantum.cg import CG

from qmkit.constants import HBAR

PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = (PAULI_X, PAULI_Y, PAULI_Z)

SPIN_UP = np.array([1, 0], dtype=complex)
SPIN_DOWN = np.array([0, 1], dtype=complex)


def _check_j(j: float) -> None:
    if j < 0 or not float(2 * j).is_integer():
        raise ValueError("j must be a non-negative integer or half-integer")


def m_values(j: float) -> np.ndarray:
    """Magnetic quantum numbers j, j-1, ..., -j (the basis ordering used here)."""
    _check_j(j)
    return j - np.arange(int(round(2 * j)) + 1)


def ladder_operators(j: float, hbar: float = HBAR) -> tuple[np.ndarray, np.ndarray]:
    """(J+, J-) with J+|j,m> = hbar sqrt(j(j+1) - m(m+1)) |j,m+1>."""
    m = m_values(j)
    # J+ maps index k (m) to index k-1 (m+1): superdiagonal entries
    coeffs = hbar * np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1))
    J_plus = np.diag(coeffs, 1).astype(complex)
    return J_plus, J_plus.conj().T


def angular_momentum_matrices(
    j: float, hbar: float = HBAR
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Jx, Jy, Jz) for angular momentum j; for j = 1/2 these equal (hbar/2) sigma."""
    J_plus, J_minus = ladder_operators(j, hbar)
    Jx = (J_plus + J_minus) / 2
    Jy = (J_plus - J_minus) / 2j
    Jz = hbar * np.diag(m_values(j)).astype(complex)
    return Jx, Jy, Jz


def total_angular_momentum_squared(j: float, hbar: float = HBAR) -> np.ndarray:
    """J^2 = Jx^2 + Jy^2 + Jz^2 (equal to hbar^2 j(j+1) times the identity)."""
    return sum(J @ J for J in angular_momentum_matrices(j, hbar))


def spin_half_operators(hbar: float = HBAR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Sx, Sy, Sz) = (hbar / 2) (sigma_x, sigma_y, sigma_z)."""
    return tuple(hbar / 2 * s for s in PAULI)


def spinor(theta: float, phi: float) -> np.ndarray:
    """Spin-1/2 state pointing along (theta, phi): cos(theta/2)|up> + e^(i phi) sin(theta/2)|down>."""
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])


def spin_expectation(state: np.ndarray, hbar: float = HBAR) -> np.ndarray:
    """(<Sx>, <Sy>, <Sz>) for a normalized spin-1/2 state."""
    state = np.asarray(state)
    return np.array([np.real(np.conj(state) @ S @ state) for S in spin_half_operators(hbar)])


def larmor_precession(
    state: np.ndarray, field: np.ndarray, t: np.ndarray, gyromagnetic_ratio: float
) -> np.ndarray:
    """
    Evolve a spin-1/2 state under H = -gamma S.B for a static field B:

        U(t) = cos(omega t / 2) I + i sin(omega t / 2) (n.sigma),  omega = gamma |B|

    The spin expectation precesses about B at the Larmor frequency omega.
    Returns shape (len(t), 2) for array `t`, or (2,) for scalar `t`.
    """
    field = np.asarray(field, dtype=float)
    B = np.linalg.norm(field)
    n_sigma = sum(c * s for c, s in zip(field / B, PAULI))
    ts = np.atleast_1d(t)
    half_angles = gyromagnetic_ratio * B * ts / 2
    U = (
        np.cos(half_angles)[:, None, None] * np.eye(2)
        + 1j * np.sin(half_angles)[:, None, None] * n_sigma
    )
    out = U @ np.asarray(state, dtype=complex)
    return out if np.ndim(t) else out[0]


def clebsch_gordan(j1: float, m1: float, j2: float, m2: float, j: float, m: float) -> float:
    """
    Clebsch-Gordan coefficient <j1 m1; j2 m2 | j m> (Condon-Shortley convention),
    evaluated exactly with sympy and returned as a float.
    """
    args = [Rational(v).limit_denominator(2) for v in (j1, m1, j2, m2, j, m)]
    return float(CG(*args).doit())


def coupled_basis(j1: float, j2: float) -> list[tuple[float, float, np.ndarray]]:
    """
    Expand every coupled state |j, m> (|j1 - j2| <= j <= j1 + j2) in the
    uncoupled product basis |j1 m1> (x) |j2 m2>, ordered like np.kron of the
    single-particle bases. Returns a list of (j, m, vector).
    """
    m1s, m2s = m_values(j1), m_values(j2)
    states = []
    for j in np.arange(j1 + j2, abs(j1 - j2) - 1e-9, -1):
        for m in m_values(j):
            vec = np.array(
                [
                    clebsch_gordan(j1, a, j2, b, j, m) if np.isclose(a + b, m) else 0.0
                    for a in m1s
                    for b in m2s
                ]
            )
            states.append((float(j), float(m), vec))
    return states
