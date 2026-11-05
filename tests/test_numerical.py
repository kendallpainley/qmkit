"""
Tests for qmkit.numerical modules: each solver is driven toward a case with
a known analytic answer and checked for convergence, not just that it runs.
"""
import numpy as np
import pytest

from qmkit.analytic import finite_well, harmonic_oscillator as ho, infinite_well
from qmkit.constants import ELECTRON_MASS
from qmkit.numerical import finite_difference, shooting_method
from qmkit.numerical.utils import interior_grid
from qmkit.potentials.harmonic import harmonic
from qmkit.potentials.square_well import finite_well as finite_well_potential


def test_finite_difference_infinite_well_converges_quadratically():
    L = 1e-9
    exact = np.array([infinite_well.energy(n, L, ELECTRON_MASS) for n in (1, 2, 3)])
    errors = []
    for n_points in (200, 400):
        x, _ = interior_grid(0, L, n_points)
        E, _ = finite_difference.solve(x, np.zeros_like(x), ELECTRON_MASS, n_states=3)
        errors.append(np.max(np.abs(E - exact) / exact))
    assert errors[1] < 1e-4
    # doubling the resolution should cut the error by ~4 (O(dx^2))
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)


def test_finite_difference_eigenstates_match_analytic():
    L = 1.0
    x, dx = interior_grid(0, L, 1000)
    _, states = finite_difference.solve(x, np.zeros_like(x), 1.0, n_states=3, hbar=1.0)
    for n, psi in enumerate(states, start=1):
        assert psi == pytest.approx(infinite_well.wavefunction(x, n, L), abs=1e-4)


def test_finite_difference_harmonic_oscillator():
    x, _ = interior_grid(-10, 10, 2000)
    E, _ = finite_difference.solve(x, harmonic(x, 1.0, 1.0), 1.0, n_states=6, hbar=1.0)
    assert E == pytest.approx(np.arange(6) + 0.5, rel=1e-4)


def test_finite_difference_hamiltonian_matrix_agrees_with_solver():
    x, _ = interior_grid(-5, 5, 300)
    V = harmonic(x, 1.0, 1.0)
    H = finite_difference.hamiltonian(x, V, 1.0, hbar=1.0)
    E_dense = np.linalg.eigvalsh(H)[:4]
    E_tri, _ = finite_difference.solve(x, V, 1.0, n_states=4, hbar=1.0)
    assert E_dense == pytest.approx(E_tri)


def test_shooting_method_harmonic_oscillator():
    x, _ = interior_grid(-8, 8, 1600)
    E, states = shooting_method.solve(x, harmonic(x, 1.0, 1.0), 1.0, n_states=5, hbar=1.0)
    assert E == pytest.approx(np.arange(5) + 0.5, rel=1e-6)
    psi0 = ho.wavefunction(x, 0, 1.0, 1.0, hbar=1.0)
    assert states[0] == pytest.approx(psi0, abs=1e-5)


def test_shooting_method_is_more_accurate_than_finite_difference():
    # Numerov is O(dx^4) vs O(dx^2) for the 3-point stencil
    x, _ = interior_grid(-8, 8, 400)
    V = harmonic(x, 1.0, 1.0)
    E_fd, _ = finite_difference.solve(x, V, 1.0, n_states=3, hbar=1.0)
    E_sh, _ = shooting_method.solve(x, V, 1.0, n_states=3, hbar=1.0)
    exact = np.arange(3) + 0.5
    assert np.max(np.abs(E_sh - exact)) < np.max(np.abs(E_fd - exact)) / 50


def test_numerical_solvers_reproduce_finite_well():
    width, depth = 2.0, 12.5
    exact, _ = finite_well.bound_states(width, depth, 1.0, 1.0)
    # potentials.finite_well spans [0, width]; shift the grid so it is centered
    x, _ = interior_grid(-8, 8, 3000)
    V = finite_well_potential(x + width / 2, width, depth)
    E_fd, _ = finite_difference.solve(x, V, 1.0, n_states=len(exact), hbar=1.0)
    E_sh, _ = shooting_method.solve(x, V, 1.0, n_states=len(exact), hbar=1.0, e_max=0.0)
    # the discontinuous wall limits both methods to O(dx) accuracy
    assert E_fd == pytest.approx(exact, abs=5e-3 * depth)
    assert E_sh == pytest.approx(exact, abs=5e-3 * depth)
