"""
First Born approximation scattering amplitude and differential cross section.

Key formulas (see docs/math-reference.md for full derivations):
- f(theta) = -(m / 2*pi*hbar^2) * integral of exp(-i q . r') V(r') d3r'

For a central potential the angular integrals reduce this to
    f(q) = -(2m / hbar^2 q) integral_0^inf r V(r) sin(q r) dr,   q = 2k sin(theta/2).
Valid when the potential is weak compared with the kinetic energy.
"""

from collections.abc import Callable

import numpy as np
from scipy.integrate import quad, trapezoid

from qmkit.constants import HBAR


def momentum_transfer(k: float, theta: np.ndarray) -> np.ndarray:
    """|k' - k| = 2 k sin(theta / 2) for elastic scattering through angle theta."""
    return 2 * k * np.sin(np.asarray(theta) / 2)


def central_amplitude(
    potential: Callable[[float], float],
    q: np.ndarray,
    mass: float,
    r_max: float,
    hbar: float = HBAR,
) -> np.ndarray:
    """
    Born amplitude f(q) for a central potential V(r), integrating out to
    `r_max` (choose it where V is negligible). Adaptive quadrature never
    samples r = 0, so potentials singular there (Coulomb-like) are fine.
    """
    q = np.atleast_1d(np.asarray(q, dtype=float))
    out = np.empty_like(q)
    for i, qi in enumerate(q):
        if qi == 0:
            val, _ = quad(lambda r: r**2 * potential(r), 0, r_max, limit=400)
            out[i] = -2 * mass / hbar**2 * val
        else:
            val, _ = quad(lambda r, qi=qi: r * potential(r) * np.sin(qi * r), 0, r_max, limit=400)
            out[i] = -2 * mass / (hbar**2 * qi) * val
    return out


def yukawa_amplitude(
    q: np.ndarray, strength: float, mu: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """Closed-form Born amplitude for V(r) = strength e^(-mu r) / r: f = -2 m strength / (hbar^2 (mu^2 + q^2))."""
    q = np.asarray(q, dtype=float)
    return -2 * mass * strength / (hbar**2 * (mu**2 + q**2))


def rutherford_cross_section(
    theta: np.ndarray, k: float, strength: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """
    dsigma/dOmega = (m strength / (2 hbar^2 k^2 sin^2(theta/2)))^2 for V = strength / r
    (the mu -> 0 limit of Yukawa, coinciding with the exact classical result).
    """
    s2 = np.sin(np.asarray(theta) / 2) ** 2
    return (mass * strength / (2 * hbar**2 * k**2 * s2)) ** 2


def differential_cross_section(amplitude: np.ndarray) -> np.ndarray:
    """dsigma/dOmega = |f|^2."""
    return np.abs(amplitude) ** 2


def total_cross_section(theta: np.ndarray, dsigma_domega: np.ndarray) -> float:
    """sigma = 2 pi integral dsigma/dOmega sin(theta) dtheta (azimuthally symmetric)."""
    theta = np.asarray(theta)
    return float(2 * np.pi * trapezoid(dsigma_domega * np.sin(theta), theta))
