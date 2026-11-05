"""
Breit-Wigner resonance lineshapes and phase-shift analysis near a resonance.

Near an isolated resonance in partial wave l,
    delta_l(E) = delta_bg + arctan[(Gamma/2) / (E_R - E)]
rises by pi through the resonance, passing delta_l - delta_bg = pi/2 at
E = E_R with slope d delta / dE = 2 / Gamma, and the partial cross section
takes the Breit-Wigner form
    sigma_l(E) = (4 pi / k^2)(2l + 1) (Gamma/2)^2 / [(E - E_R)^2 + (Gamma/2)^2].
"""

import numpy as np


def breit_wigner(energy: np.ndarray, resonance_energy: float, width: float) -> np.ndarray:
    """Normalized-to-peak Lorentzian (Gamma/2)^2 / [(E - E_R)^2 + (Gamma/2)^2]."""
    half = width / 2
    return half**2 / ((np.asarray(energy) - resonance_energy) ** 2 + half**2)


def breit_wigner_cross_section(
    energy: np.ndarray, resonance_energy: float, width: float, k: np.ndarray, l: int = 0
) -> np.ndarray:
    """Resonant partial cross section; peaks at the unitarity limit 4 pi (2l+1) / k^2."""
    return (
        4 * np.pi / np.asarray(k) ** 2 * (2 * l + 1) * breit_wigner(energy, resonance_energy, width)
    )


def resonance_phase_shift(
    energy: np.ndarray, resonance_energy: float, width: float, background: float = 0.0
) -> np.ndarray:
    """delta(E) = background + arctan2(Gamma/2, E_R - E), rising continuously from 0 to pi."""
    return background + np.arctan2(width / 2, resonance_energy - np.asarray(energy))


def find_resonance(energies: np.ndarray, phase_shift: np.ndarray) -> tuple[float, float]:
    """
    Locate a resonance from sampled phase shifts: E_R is where the
    (unwrapped) phase rises fastest, and Gamma = 2 / (d delta / dE) there.
    Returns (E_R, Gamma).
    """
    energies = np.asarray(energies, dtype=float)
    delta = np.unwrap(np.asarray(phase_shift, dtype=float), period=np.pi)
    slope = np.gradient(delta, energies)
    i = int(np.argmax(slope))
    if 0 < i < len(energies) - 1:
        # parabolic refinement of the slope maximum
        s0, s1, s2 = slope[i - 1 : i + 2]
        e0, e1, e2 = energies[i - 1 : i + 2]
        denom = s0 - 2 * s1 + s2
        offset = 0.5 * (s0 - s2) / denom if denom != 0 else 0.0
        E_R = e1 + offset * (e2 - e0) / 2
        peak = s1 - 0.25 * (s0 - s2) * offset
    else:
        E_R, peak = energies[i], slope[i]
    return float(E_R), float(2 / peak)
