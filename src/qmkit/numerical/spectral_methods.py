"""
Basis-set (spectral) diagonalization: discrete variable representation (DVR) and harmonic-oscillator basis expansions.

- Sinc DVR (Colbert & Miller 1992): on a uniform grid the kinetic matrix is
      T_ii = (hbar^2 / 2m dx^2) pi^2 / 3,   T_ij = (hbar^2 / 2m dx^2) 2 (-1)^(i-j) / (i-j)^2
  and V is diagonal. Converges exponentially for smooth potentials, far
  faster than the 3-point finite-difference stencil.
- Harmonic-oscillator basis: H_mn = hbar omega (n + 1/2) delta_mn + <m|V - 1/2 m omega^2 x^2|n>,
  with the matrix elements computed by Gauss-Hermite quadrature.
"""
from typing import Callable

import numpy as np
from numpy.polynomial.hermite import hermgauss

from qmkit.analytic import harmonic_oscillator as ho
from qmkit.constants import HBAR
from qmkit.numerical.utils import grid_spacing, normalize_columns
from qmkit.potentials.custom import validate_potential


def sinc_dvr_kinetic(n_points: int, dx: float, mass: float, hbar: float = HBAR) -> np.ndarray:
    """Colbert-Miller sinc-DVR kinetic energy matrix on a uniform grid."""
    i = np.arange(n_points)
    diff = i[:, None] - i[None, :]
    with np.errstate(divide="ignore"):
        T = 2.0 * (-1.0) ** diff / diff ** 2
    T[i, i] = np.pi ** 2 / 3
    return hbar ** 2 / (2 * mass * dx ** 2) * T


def sinc_dvr(
    x: np.ndarray, V: np.ndarray, mass: float, n_states: int = 10, hbar: float = HBAR
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lowest `n_states` eigenpairs via sinc DVR, same output layout as
    `finite_difference.solve`. Dense O(N^3), so keep the grid modest --
    DVR needs far fewer points than finite differences.
    """
    dx = grid_spacing(x)
    V = validate_potential(x, V)
    H = sinc_dvr_kinetic(len(x), dx, mass, hbar) + np.diag(V)
    energies, vecs = np.linalg.eigh(H)
    return energies[:n_states], normalize_columns(vecs[:, :n_states].T, dx)


def oscillator_basis_hamiltonian(
    potential: Callable[[np.ndarray], np.ndarray],
    n_basis: int,
    mass: float,
    omega: float,
    hbar: float = HBAR,
    n_quadrature: int | None = None,
) -> np.ndarray:
    """
    Matrix of H = p^2/2m + V(x) in the first `n_basis` eigenstates of an
    oscillator with frequency `omega` (choose omega to match the curvature
    of V near its minimum for fastest convergence).
    """
    n_quadrature = n_quadrature or 2 * n_basis + 40
    xi, w = hermgauss(n_quadrature)
    ell = ho.characteristic_length(mass, omega, hbar)
    xq = ell * xi
    # psi_n(x) * psi_m(x) dx = (stuff) e^{-xi^2} d xi: undo the weight
    phis = np.array([ho.wavefunction(xq, n, mass, omega, hbar) for n in range(n_basis)])
    weights = w * np.exp(xi ** 2) * ell
    dV = potential(xq) - 0.5 * mass * omega ** 2 * xq ** 2
    H = (phis * (weights * dV)) @ phis.T
    H += np.diag([ho.energy(n, omega, hbar) for n in range(n_basis)])
    return H


def oscillator_basis_solve(
    potential: Callable[[np.ndarray], np.ndarray],
    n_basis: int,
    mass: float,
    omega: float,
    n_states: int = 10,
    hbar: float = HBAR,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Eigenvalues of `oscillator_basis_hamiltonian`, plus eigenvectors as
    number-basis coefficients (shape (n_states, n_basis)). Energies are
    variational upper bounds that decrease monotonically with n_basis.
    """
    energies, vecs = np.linalg.eigh(oscillator_basis_hamiltonian(potential, n_basis, mass, omega, hbar))
    return energies[:n_states], vecs[:, :n_states].T
