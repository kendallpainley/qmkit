"""
Kronig-Penney periodic delta-function lattice potential; setup for band-structure calculations.

Lattice: V(x) = alpha * sum_n delta(x - n*a), with lattice spacing a and
strength alpha (alpha > 0 repulsive). Bloch's theorem gives the dispersion

    cos(k a) = cos(q a) + (m alpha / (hbar^2 q)) sin(q a),   q = sqrt(2 m E) / hbar

and energies are allowed only where the right-hand side lies in [-1, 1].
"""
import numpy as np

from qmkit.constants import HBAR


def kronig_penney(
    x: np.ndarray, spacing: float, strength: float, width: float | None = None
) -> np.ndarray:
    """
    Grid representation of the delta-comb V(x) = alpha * sum_n delta(x - n a).

    Each delta is approximated by a rectangular spike of height alpha/width
    (default width: the grid spacing), so the integrated strength is alpha.
    Intended for feeding the lattice into grid-based numerical solvers.
    """
    x = np.asarray(x)
    if width is None:
        width = x[1] - x[0]
    # distance to the nearest lattice site
    d = np.abs(x - spacing * np.round(x / spacing))
    return np.where(d < width / 2, strength / width, 0.0)


def dispersion_rhs(
    energy: np.ndarray, spacing: float, strength: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Right-hand side of the Kronig-Penney dispersion relation,
    cos(qa) + (m alpha/(hbar^2 q)) sin(qa), for energies E > 0.
    """
    q = np.sqrt(2 * mass * np.asarray(energy, dtype=float)) / hbar
    qa = q * spacing
    return np.cos(qa) + (mass * strength * spacing / hbar ** 2) * np.sinc(qa / np.pi)


def is_allowed(
    energy: np.ndarray, spacing: float, strength: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """Boolean mask: True where `energy` lies inside an allowed band."""
    return np.abs(dispersion_rhs(energy, spacing, strength, mass, hbar)) <= 1


def crystal_momentum(
    energy: np.ndarray, spacing: float, strength: float, mass: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Bloch wavenumber k in the reduced zone [0, pi/a] for each energy;
    NaN inside band gaps.
    """
    rhs = dispersion_rhs(energy, spacing, strength, mass, hbar)
    with np.errstate(invalid="ignore"):
        k = np.arccos(rhs) / spacing
    return np.where(np.abs(rhs) <= 1, k, np.nan)
