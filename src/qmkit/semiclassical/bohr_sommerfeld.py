"""
Bohr-Sommerfeld quantization condition for semiclassical energy levels.

Key formulas (see docs/math-reference.md for full derivations):
- closed integral of p dx = (n + 1/2) h

The closed-orbit action is twice the turning-point-to-turning-point integral
used in `qmkit.semiclassical.wkb`, so this condition is the WKB one written
in terms of the full orbit. The original Bohr-Sommerfeld rule (no 1/2) is
available via `maslov_index=0`. For the harmonic oscillator the 1/2 version
is exact; the old rule misses the zero-point energy entirely.
"""

import numpy as np

from qmkit.constants import HBAR
from qmkit.semiclassical import wkb
from qmkit.semiclassical.wkb import Potential


def closed_orbit_action(
    potential: Potential, energy: float, x_min: float, x_max: float, mass: float
) -> float:
    """Contour integral of p dx around the classical orbit at energy E."""
    return 2 * wkb.action(potential, energy, x_min, x_max, mass)


def quantized_energies(
    potential: Potential,
    x_min: float,
    x_max: float,
    mass: float,
    n_states: int = 5,
    hbar: float = HBAR,
    maslov_index: float = 0.5,
) -> np.ndarray:
    """
    Energies satisfying closed integral p dx = (n + maslov_index) h.
    With maslov_index = 0 the n = 0 solution is the classical minimum, so
    levels are returned for n = 1..n_states in that case (the old quantum
    theory's convention); otherwise n = 0..n_states-1.
    """
    # n = 1, 2, ... with offset 0 is the same condition as n = 0, 1, ... with offset 1
    offset = 1.0 if maslov_index == 0 else maslov_index
    return wkb.quantized_energies(potential, x_min, x_max, mass, n_states, hbar, offset)
