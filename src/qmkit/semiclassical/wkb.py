"""
WKB approximation: connection formulas, quantization condition, and tunneling probability for arbitrary potential barriers.

Key formulas (see docs/math-reference.md for full derivations):
- T ~ exp(-2 * integral of kappa(x) dx) between classical turning points
- Quantization (two smooth turning points): integral of p dx = (n + 1/2) pi hbar

Potentials here are Python callables V(x) (scalar in, scalar out) so the
action integrals can use adaptive quadrature and exact turning points
rather than a fixed grid.
"""
from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from qmkit.constants import HBAR
from qmkit.numerical.utils import find_roots

Potential = Callable[[float], float]


def turning_points(
    potential: Potential, energy: float, x_min: float, x_max: float, n_samples: int = 2000
) -> np.ndarray:
    """
    Classical turning points (where V(x) - E changes sign) on [x_min, x_max],
    ascending. Jumps across E in a discontinuous potential count too.
    """
    return find_roots(lambda x: potential(x) - energy, x_min, x_max, n_samples, reject_poles=False)


def _momentum_integral(potential: Potential, energy: float, a: float, b: float, mass: float) -> float:
    # integral of sqrt(2m|E - V|) between turning points; the sqrt endpoint
    # singularity in the derivative is handled well by quad.
    val, _ = quad(lambda x: np.sqrt(2 * mass * abs(energy - potential(x))), a, b, limit=200)
    return val


def tunneling_probability(
    potential: Potential,
    energy: float,
    x_min: float,
    x_max: float,
    mass: float,
    hbar: float = HBAR,
) -> float:
    """
    WKB transmission T ~ exp(-2/hbar * integral of sqrt(2m(V - E)) dx) over
    every classically forbidden region (V > E) inside [x_min, x_max].
    Accurate for thick, smooth barriers (T << 1); returns 1.0 if E is above
    the barrier everywhere.
    """
    pts = np.concatenate(([x_min], turning_points(potential, energy, x_min, x_max), [x_max]))
    exponent = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        if potential(0.5 * (a + b)) > energy:
            exponent += _momentum_integral(potential, energy, a, b, mass)
    return float(np.exp(-2 * exponent / hbar))


def action(
    potential: Potential, energy: float, x_min: float, x_max: float, mass: float
) -> float:
    """
    Half-orbit action integral of p dx between the outermost pair of turning
    points of a single well (the closed-orbit action is twice this).
    """
    pts = turning_points(potential, energy, x_min, x_max)
    if len(pts) < 2:
        raise ValueError(f"energy {energy} does not give two turning points in [{x_min}, {x_max}]")
    return _momentum_integral(potential, energy, pts[0], pts[-1], mass)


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
    Solve integral of p dx = (n + maslov_index) pi hbar for n = 0..n_states-1.

    `maslov_index` = 1/2 is the standard WKB result for two smooth turning
    points (exact for the harmonic oscillator); 0 gives the "old" Bohr
    quantization. The well is assumed to be single and to lie inside
    [x_min, x_max], with V(x_min), V(x_max) above every requested level.
    """
    v_lo = min(potential(x) for x in np.linspace(x_min, x_max, 2001))
    v_hi = min(potential(x_min), potential(x_max))
    span = v_hi - v_lo
    e_lo = v_lo + 1e-12 * span

    def mismatch(E, n):
        pts = turning_points(potential, E, x_min, x_max)
        # just above the minimum the turning points can fall between scan samples
        S = _momentum_integral(potential, E, pts[0], pts[-1], mass) if len(pts) >= 2 else 0.0
        return S - (n + maslov_index) * np.pi * hbar

    energies = []
    for n in range(n_states):
        e_hi = v_hi - 1e-12 * span
        if mismatch(e_hi, n) < 0:
            raise ValueError(f"level n={n} lies above the domain edges; widen [x_min, x_max]")
        energies.append(brentq(mismatch, e_lo, e_hi, args=(n,), xtol=1e-14 * span))
    return np.array(energies)
