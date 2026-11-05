"""
Morse potential for modeling molecular vibration: V(r) = D_e * (1 - exp(-a * (r - r_e)))^2.
"""
import numpy as np

from qmkit.constants import HBAR


def morse(r: np.ndarray, depth: float, width: float, r_eq: float) -> np.ndarray:
    """
    V(r) = D_e (1 - exp(-a (r - r_e)))^2, with depth D_e, range parameter
    a (`width`, units of 1/length), and equilibrium separation r_e.
    Zero at r_e, tending to D_e as r -> infinity.
    """
    return depth * (1 - np.exp(-width * (np.asarray(r) - r_eq))) ** 2


def morse_energy(
    n: int, depth: float, width: float, mass: float, hbar: float = HBAR
) -> float:
    """
    Exact Morse vibrational level (measured from the potential minimum):

        E_n = hbar*omega0*(n + 1/2) - [hbar*omega0*(n + 1/2)]^2 / (4 D_e),
        omega0 = a * sqrt(2 D_e / m)

    Valid for n up to the last bound level, n < sqrt(2 m D_e)/(a hbar) - 1/2.
    """
    n_max = morse_num_bound_states(depth, width, mass, hbar)
    if not 0 <= n < n_max:
        raise ValueError(f"n must satisfy 0 <= n < {n_max} for these parameters")
    omega0 = width * np.sqrt(2 * depth / mass)
    x = hbar * omega0 * (n + 0.5)
    return x - x ** 2 / (4 * depth)


def morse_num_bound_states(
    depth: float, width: float, mass: float, hbar: float = HBAR
) -> int:
    """Number of bound vibrational levels: floor(lambda - 1/2) + 1, lambda = sqrt(2 m D_e)/(a hbar)."""
    lam = np.sqrt(2 * mass * depth) / (width * hbar)
    return int(np.floor(lam - 0.5)) + 1
