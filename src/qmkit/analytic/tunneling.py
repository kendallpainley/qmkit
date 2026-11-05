"""
Step and rectangular potential barriers: transmission/reflection coefficients, plus the WKB tunneling probability for arbitrary barriers.

Key formulas (see docs/math-reference.md for full derivations):
- T = [1 + V0^2 sinh^2(kappa*a) / (4E(V0-E))]^-1  (rectangular barrier)

The rectangular-barrier formula is evaluated in the form
    T = [1 + (V0^2 / 4E) (2 m a^2 / hbar^2) (sinh(kappa a) / (kappa a))^2]^-1
with complex kappa, so a single expression covers E < V0 (sinh), E > V0
(sinh -> sin, giving transmission resonances), and E = V0 (the limit).
"""
import numpy as np

from qmkit.constants import HBAR
from qmkit.semiclassical.wkb import tunneling_probability as wkb_transmission  # noqa: F401


def step_transmission(energy: np.ndarray, step_height: float) -> np.ndarray:
    """
    Transmission through a potential step of height V0 (incident from the
    low side): T = 4 k1 k2 / (k1 + k2)^2 for E > V0, and 0 for E <= V0.
    Depends only on E / V0, so no mass is needed.
    """
    energy = np.asarray(energy, dtype=float)
    k1 = np.sqrt(energy)
    k2 = np.sqrt(np.clip(energy - step_height, 0, None))
    return np.where(energy > step_height, 4 * k1 * k2 / (k1 + k2) ** 2, 0.0)


def step_reflection(energy: np.ndarray, step_height: float) -> np.ndarray:
    """Reflection off a potential step, R = 1 - T."""
    return 1 - step_transmission(energy, step_height)


def rectangular_barrier_transmission(
    energy: np.ndarray, height: float, width: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Transmission through a rectangular barrier of height V0 and width a,
    valid for any E > 0 (tunneling below V0, resonances above it).
    """
    energy = np.asarray(energy, dtype=float)
    if np.any(energy <= 0):
        raise ValueError("energy must be positive")
    z = np.sqrt((2 * mass * (height - energy)).astype(complex)) * width / hbar
    small = np.abs(z) < 1e-8
    sinhc = np.where(small, 1.0, np.sinh(np.where(small, 1.0, z)) / np.where(small, 1.0, z))
    sinhc2 = np.real(sinhc ** 2)
    return 1 / (1 + height ** 2 / (4 * energy) * (2 * mass * width ** 2 / hbar ** 2) * sinhc2)


def rectangular_barrier_reflection(
    energy: np.ndarray, height: float, width: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """Reflection off a rectangular barrier, R = 1 - T."""
    return 1 - rectangular_barrier_transmission(energy, height, width, mass, hbar)
