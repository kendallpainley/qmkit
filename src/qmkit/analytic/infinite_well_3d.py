"""
Separable 3D particle-in-a-box: psi(x,y,z) is a product of three 1D infinite-well solutions; includes degeneracy analysis.

Key formulas (see docs/math-reference.md for full derivations):
- E = (hbar^2 pi^2 / 2m) * (nx^2/Lx^2 + ny^2/Ly^2 + nz^2/Lz^2)

`lengths` is always a 3-tuple (Lx, Ly, Lz).
"""

import itertools

import numpy as np

from qmkit.analytic import infinite_well
from qmkit.constants import HBAR


def energy(
    nx: int, ny: int, nz: int, lengths: tuple[float, float, float], mass: float, hbar: float = HBAR
) -> float:
    """Energy of state (nx, ny, nz), each quantum number >= 1."""
    if min(nx, ny, nz) < 1:
        raise ValueError("quantum numbers must be positive integers (>= 1)")
    Lx, Ly, Lz = lengths
    return (hbar**2 * np.pi**2 / (2 * mass)) * (nx**2 / Lx**2 + ny**2 / Ly**2 + nz**2 / Lz**2)


def wavefunction(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    lengths: tuple[float, float, float],
) -> np.ndarray:
    """psi(x, y, z) = psi_nx(x) psi_ny(y) psi_nz(z); broadcasts like numpy (e.g. meshgrid inputs)."""
    Lx, Ly, Lz = lengths
    return (
        infinite_well.wavefunction(np.asarray(x), nx, Lx)
        * infinite_well.wavefunction(np.asarray(y), ny, Ly)
        * infinite_well.wavefunction(np.asarray(z), nz, Lz)
    )


def energy_levels(
    lengths: tuple[float, float, float],
    mass: float,
    n_max: int = 6,
    rtol: float = 1e-9,
    hbar: float = HBAR,
) -> list[tuple[float, list[tuple[int, int, int]]]]:
    """
    Distinct energy levels from all (nx, ny, nz) with each n <= n_max, as a
    list of (energy, [states sharing it]) sorted by energy; the degeneracy of
    a level is the length of its state list.

    Only levels below the smallest energy with some n = n_max + 1 are
    returned, so every listed degeneracy is complete.
    """
    cutoff = min(
        energy(n_max + 1, 1, 1, lengths, mass, hbar),
        energy(1, n_max + 1, 1, lengths, mass, hbar),
        energy(1, 1, n_max + 1, lengths, mass, hbar),
    )
    states = sorted(
        (energy(*n, lengths, mass, hbar), n)
        for n in itertools.product(range(1, n_max + 1), repeat=3)
    )
    levels: list[tuple[float, list[tuple[int, int, int]]]] = []
    for E, n in states:
        if E >= cutoff * (1 - rtol):
            break
        if levels and np.isclose(E, levels[-1][0], rtol=rtol, atol=0):
            levels[-1][1].append(n)
        else:
            levels.append((E, [n]))
    return levels
