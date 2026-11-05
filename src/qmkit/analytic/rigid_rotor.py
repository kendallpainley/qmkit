"""
Diatomic rigid rotor: rotational energy levels and spectra.

Key formulas (see docs/math-reference.md for full derivations):
- E_J = hbar^2 * J(J+1) / (2I)

Electric-dipole selection rule: Delta J = +/-1, so absorption lines sit at
E_{J+1} - E_J = 2B(J+1) with B = hbar^2 / (2I) -- evenly spaced by 2B.
"""
import numpy as np

from qmkit.constants import BOLTZMANN, HBAR, PLANCK_H, SPEED_OF_LIGHT


def reduced_mass(m1: float, m2: float) -> float:
    """mu = m1 m2 / (m1 + m2)."""
    return m1 * m2 / (m1 + m2)


def moment_of_inertia(m1: float, m2: float, bond_length: float) -> float:
    """I = mu r^2 for a diatomic with atomic masses m1, m2 and bond length r."""
    return reduced_mass(m1, m2) * bond_length ** 2


def rotational_constant(inertia: float, hbar: float = HBAR) -> float:
    """B = hbar^2 / (2I), in joules."""
    return hbar ** 2 / (2 * inertia)


def rotational_constant_wavenumber(inertia: float) -> float:
    """B in spectroscopists' units of cm^-1: B / (h c), with c in cm/s."""
    return rotational_constant(inertia) / (PLANCK_H * SPEED_OF_LIGHT * 100)


def energy(J: int, inertia: float, hbar: float = HBAR) -> float:
    """E_J = hbar^2 J (J+1) / (2I) for J = 0, 1, 2, ..."""
    if J < 0:
        raise ValueError("J must be a non-negative integer")
    return rotational_constant(inertia, hbar) * J * (J + 1)


def degeneracy(J: int) -> int:
    """Each level is (2J + 1)-fold degenerate (m_J = -J..J)."""
    return 2 * J + 1


def transition_energies(J_max: int, inertia: float, hbar: float = HBAR) -> np.ndarray:
    """Absorption line energies E_{J+1} - E_J = 2B(J+1) for J = 0..J_max-1."""
    J = np.arange(J_max)
    return 2 * rotational_constant(inertia, hbar) * (J + 1)


def thermal_populations(J_max: int, inertia: float, temperature: float) -> np.ndarray:
    """
    Boltzmann populations of levels J = 0..J_max, including degeneracy:
    P_J proportional to (2J+1) exp(-E_J / kT), normalized over the levels returned.
    The most populated level sits near J ~ sqrt(kT / 2B) - 1/2.
    """
    J = np.arange(J_max + 1)
    B = rotational_constant(inertia)
    weights = (2 * J + 1) * np.exp(-B * J * (J + 1) / (BOLTZMANN * temperature))
    return weights / weights.sum()
