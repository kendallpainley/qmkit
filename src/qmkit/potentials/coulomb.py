"""
Coulomb potential V(r) = -e^2 / (4 * pi * epsilon_0 * r) for hydrogen-like systems, plus a screened/Yukawa variant.
"""
import numpy as np

from qmkit.constants import ELEMENTARY_CHARGE, EPSILON_0


def coulomb(r: np.ndarray, Z: int = 1) -> np.ndarray:
    """Attractive Coulomb potential V(r) = -Z e^2 / (4 pi eps_0 r), in joules."""
    return -Z * ELEMENTARY_CHARGE ** 2 / (4 * np.pi * EPSILON_0 * np.asarray(r))


def yukawa(r: np.ndarray, screening_length: float, Z: int = 1) -> np.ndarray:
    """Screened Coulomb (Yukawa) potential V(r) = coulomb(r) * exp(-r / lambda)."""
    r = np.asarray(r)
    return coulomb(r, Z) * np.exp(-r / screening_length)
