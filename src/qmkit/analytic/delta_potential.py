"""
Bound state of an attractive delta-function well, and scattering (transmission/reflection) off a delta-function barrier.

V(x) = -alpha delta(x) with alpha > 0 for the well (alpha < 0 is a barrier).
The delta forces a jump in psi': psi'(0+) - psi'(0-) = -(2 m alpha / hbar^2) psi(0).

- Single bound state: E = -m alpha^2 / (2 hbar^2),  psi(x) = sqrt(kappa) exp(-kappa |x|),  kappa = m alpha / hbar^2
- Scattering: T = 1 / (1 + beta^2),  R = beta^2 / (1 + beta^2),  beta = m alpha / (hbar^2 k)
  (identical for well and barrier -- only alpha^2 enters)
"""
import numpy as np

from qmkit.constants import HBAR


def bound_state_energy(strength: float, mass: float, hbar: float = HBAR) -> float:
    """E = -m alpha^2 / (2 hbar^2) for an attractive well (strength alpha > 0)."""
    if strength <= 0:
        raise ValueError("a bound state requires an attractive well (strength > 0)")
    return -mass * strength ** 2 / (2 * hbar ** 2)


def bound_state_wavefunction(
    x: np.ndarray, strength: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """Normalized bound state psi(x) = sqrt(kappa) exp(-kappa |x|)."""
    if strength <= 0:
        raise ValueError("a bound state requires an attractive well (strength > 0)")
    kappa = mass * strength / hbar ** 2
    return np.sqrt(kappa) * np.exp(-kappa * np.abs(np.asarray(x)))


def transmission(energy: np.ndarray, strength: float, mass: float, hbar: float = HBAR) -> np.ndarray:
    """Transmission coefficient T(E) = 1 / (1 + m alpha^2 / (2 hbar^2 E)) for E > 0."""
    energy = np.asarray(energy, dtype=float)
    return 1 / (1 + mass * strength ** 2 / (2 * hbar ** 2 * energy))


def reflection(energy: np.ndarray, strength: float, mass: float, hbar: float = HBAR) -> np.ndarray:
    """Reflection coefficient R(E) = 1 - T(E)."""
    return 1 - transmission(energy, strength, mass, hbar)
