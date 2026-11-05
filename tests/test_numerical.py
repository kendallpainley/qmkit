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


# --- time evolution ---

from qmkit.numerical import time_evolution as te
from qmkit.numerical.utils import uniform_grid


def test_free_packet_spreading_split_step():
    x, dx = uniform_grid(-60, 60, 4096)
    sigma, p0 = 1.0, 2.0
    psi0 = te.gaussian_wavepacket(x, -10, sigma, p0, hbar=1.0)
    times, psi_t = te.split_step(psi0, x, np.zeros_like(x), 1.0, 0.01, 500, hbar=1.0, save_every=500)
    psi = psi_t[-1]
    prob = np.abs(psi) ** 2 * dx
    mean = np.sum(x * prob)
    width = np.sqrt(np.sum(x ** 2 * prob) - mean ** 2)
    assert te.norm(psi, dx) == pytest.approx(1.0, abs=1e-10)
    assert mean == pytest.approx(-10 + p0 * times[-1], abs=1e-6)
    assert width == pytest.approx(te.free_gaussian_width(times[-1], sigma, 1.0, hbar=1.0), rel=1e-6)


def test_crank_nicolson_conserves_norm_and_matches_split_step():
    x, dx = uniform_grid(-40, 40, 4096)
    V = harmonic(x, 1.0, 1.0)
    psi0 = te.gaussian_wavepacket(x, 2.0, 0.8, 0.0, hbar=1.0)
    _, cn = te.crank_nicolson(psi0, x, V, 1.0, 0.002, 1000, hbar=1.0, save_every=1000)
    _, ss = te.split_step(psi0, x, V, 1.0, 0.002, 1000, hbar=1.0, save_every=1000)
    assert te.norm(cn[-1], dx) == pytest.approx(te.norm(psi0, dx), abs=1e-10)
    # remaining difference is the O(dx^2) error of the finite-difference H in Crank-Nicolson
    assert np.abs(cn[-1]) ** 2 == pytest.approx(np.abs(ss[-1]) ** 2, abs=1e-3)


def test_oscillator_packet_follows_classical_motion():
    # Ehrenfest: in a harmonic well <x>(t) = x0 cos(t) exactly
    x, dx = uniform_grid(-20, 20, 1024)
    V = harmonic(x, 1.0, 1.0)
    psi0 = te.gaussian_wavepacket(x, 3.0, 1 / np.sqrt(2), 0.0, hbar=1.0)
    times, psi_t = te.split_step(psi0, x, V, 1.0, 0.005, 800, hbar=1.0, save_every=100)
    mean_x = np.sum(x * np.abs(psi_t) ** 2, axis=1) * dx
    assert mean_x == pytest.approx(3.0 * np.cos(times), abs=1e-4)


def test_eigenbasis_evolution_matches_crank_nicolson():
    x, dx = interior_grid(-10, 10, 800)
    V = harmonic(x, 1.0, 1.0)
    E, states = finite_difference.solve(x, V, 1.0, n_states=60, hbar=1.0)
    psi0 = te.gaussian_wavepacket(x, 1.5, 0.7, 0.5, hbar=1.0)
    exact = te.evolve_in_eigenbasis(psi0, E, states, dx, np.array([0.0, 2.0]), hbar=1.0)
    _, cn = te.crank_nicolson(psi0, x, V, 1.0, 0.001, 2000, hbar=1.0, save_every=2000)
    assert exact[0] == pytest.approx(psi0, abs=1e-8)
    assert cn[-1] == pytest.approx(exact[-1], abs=1e-3)
