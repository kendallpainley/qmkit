"""
Hydrogen atom radial wavefunctions (associated Laguerre polynomials), spherical harmonics, energy levels, and radial probability density.

Key formulas (see docs/math-reference.md for full derivations):
- E_n = -13.6 eV / n^2
- P(r) = r^2 |R_nl(r)|^2

Hydrogen-like ions are handled through the nuclear charge Z. The nucleus is
treated as infinitely heavy (pass a reduced-mass-corrected `bohr_radius`
to include recoil). Angles follow the physics convention: theta is the
polar angle, phi the azimuth.
"""

import numpy as np
from scipy import special
from scipy.special import gammaln

from qmkit.constants import BOHR_RADIUS, ELECTRON_VOLT, PLANCK_H, RYDBERG_ENERGY_EV, SPEED_OF_LIGHT


def _check_quantum_numbers(n: int, l: int, m: int = 0) -> None:
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0 <= l < n:
        raise ValueError("l must satisfy 0 <= l < n")
    if abs(m) > l:
        raise ValueError("m must satisfy |m| <= l")


def energy(n: int, Z: int = 1) -> float:
    """Bohr energy E_n = -Z^2 Ry / n^2, in joules."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return -(Z**2) * RYDBERG_ENERGY_EV * ELECTRON_VOLT / n**2


def transition_energy(n_upper: int, n_lower: int, Z: int = 1) -> float:
    """Photon energy E_upper - E_lower (positive for emission), in joules."""
    return energy(n_upper, Z) - energy(n_lower, Z)


def transition_wavelength(n_upper: int, n_lower: int, Z: int = 1) -> float:
    """Photon wavelength (m) for the n_upper -> n_lower transition (Rydberg formula)."""
    return PLANCK_H * SPEED_OF_LIGHT / transition_energy(n_upper, n_lower, Z)


def radial_wavefunction(
    r: np.ndarray, n: int, l: int, Z: int = 1, bohr_radius: float = BOHR_RADIUS
) -> np.ndarray:
    """
    Normalized radial function R_nl(r), with integral of r^2 R^2 dr = 1:

        R_nl = sqrt((2Z/na)^3 (n-l-1)! / (2n (n+l)!)) e^(-rho/2) rho^l L_{n-l-1}^{2l+1}(rho),
        rho = 2 Z r / (n a)
    """
    _check_quantum_numbers(n, l)
    rho = 2 * Z * np.asarray(r, dtype=float) / (n * bohr_radius)
    log_norm = 0.5 * (
        3 * np.log(2 * Z / (n * bohr_radius)) + gammaln(n - l) - np.log(2 * n) - gammaln(n + l + 1)
    )
    return (
        np.exp(log_norm)
        * np.exp(-rho / 2)
        * rho**l
        * special.eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    )


def radial_probability_density(
    r: np.ndarray, n: int, l: int, Z: int = 1, bohr_radius: float = BOHR_RADIUS
) -> np.ndarray:
    """P(r) = r^2 |R_nl(r)|^2 -- probability per unit radius."""
    r = np.asarray(r, dtype=float)
    return r**2 * radial_wavefunction(r, n, l, Z, bohr_radius) ** 2


def spherical_harmonic(l: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Y_l^m(theta, phi) with the Condon-Shortley phase (theta polar, phi azimuthal)."""
    if abs(m) > l:
        raise ValueError("m must satisfy |m| <= l")
    if hasattr(special, "sph_harm_y"):  # scipy >= 1.15
        return special.sph_harm_y(l, m, theta, phi)
    return special.sph_harm(m, l, phi, theta)


def wavefunction(
    r: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    n: int,
    l: int,
    m: int,
    Z: int = 1,
    bohr_radius: float = BOHR_RADIUS,
) -> np.ndarray:
    """Full eigenfunction psi_nlm(r, theta, phi) = R_nl(r) Y_l^m(theta, phi)."""
    _check_quantum_numbers(n, l, m)
    return radial_wavefunction(r, n, l, Z, bohr_radius) * spherical_harmonic(l, m, theta, phi)


def expectation_r(n: int, l: int, Z: int = 1, bohr_radius: float = BOHR_RADIUS) -> float:
    """<r> = (a / 2Z) [3 n^2 - l(l+1)]."""
    _check_quantum_numbers(n, l)
    return bohr_radius / (2 * Z) * (3 * n**2 - l * (l + 1))


def expectation_inverse_r(n: int, Z: int = 1, bohr_radius: float = BOHR_RADIUS) -> float:
    """<1/r> = Z / (n^2 a), independent of l (consistent with the virial theorem)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return Z / (n**2 * bohr_radius)


def degeneracy(n: int) -> int:
    """Number of (l, m) states sharing E_n, ignoring spin: n^2."""
    return n**2
