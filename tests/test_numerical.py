"""
Tests for qmkit.numerical modules: each solver is driven toward a case with
a known analytic answer and checked for convergence, not just that it runs.
"""

import numpy as np
import pytest

from qmkit.analytic import finite_well, infinite_well
from qmkit.analytic import harmonic_oscillator as ho
from qmkit.constants import ELECTRON_MASS
from qmkit.numerical import finite_difference, shooting_method
from qmkit.numerical.spectral_methods import sinc_dvr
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


def test_shooting_method_wide_grid_does_not_lose_levels():
    # the trial solution grows by ~exp(800) across the forbidden regions here
    x, dx = interior_grid(-40, 40, 4000)
    E, states = shooting_method.solve(x, harmonic(x, 1.0, 1.0), 1.0, n_states=4, hbar=1.0)
    assert E == pytest.approx(np.arange(4) + 0.5, rel=1e-6)
    for n, psi in enumerate(states):
        exact = ho.wavefunction(x, n, 1.0, 1.0, hbar=1.0)
        assert abs(np.sum(psi * exact) * dx) == pytest.approx(1.0, abs=1e-8)


def test_shooting_method_finds_closely_spaced_levels():
    # double well: tunneling splits each pair of levels by far less than the pair spacing
    x, dx = interior_grid(-6, 6, 1200)
    V = (x**2 - 6.25) ** 2 / 3
    E, states = shooting_method.solve(x, V, 1.0, n_states=6, hbar=1.0)
    E_dvr, _ = sinc_dvr(x[::4], V[::4], 1.0, n_states=6, hbar=1.0)
    assert E == pytest.approx(E_dvr, abs=1e-6)
    assert 0 < E[1] - E[0] < 0.01
    assert states @ states.T * dx == pytest.approx(np.eye(6), abs=1e-6)


@pytest.mark.filterwarnings("error")
def test_shooting_method_infinite_well():
    # a flat potential has no level below max(V); the walls are the grid ends
    x, _ = interior_grid(0, 1, 300)
    E, states = shooting_method.solve(x, np.zeros_like(x), 1.0, n_states=4, hbar=1.0)
    exact = [infinite_well.energy(n, 1.0, 1.0, hbar=1.0) for n in (1, 2, 3, 4)]
    assert E == pytest.approx(exact, rel=1e-6)
    for n, psi in enumerate(states, start=1):
        assert psi == pytest.approx(infinite_well.wavefunction(x, n, 1.0), abs=1e-5)


def test_shooting_method_si_units():
    omega = 1e15
    ell = ho.characteristic_length(ELECTRON_MASS, omega)
    x, _ = interior_grid(-8 * ell, 8 * ell, 1600)
    E, states = shooting_method.solve(x, harmonic(x, ELECTRON_MASS, omega), ELECTRON_MASS, 4)
    exact = np.array([ho.energy(n, omega) for n in range(4)])
    assert E / exact == pytest.approx(np.ones(4), rel=1e-6)
    psi0 = ho.wavefunction(x, 0, ELECTRON_MASS, omega)
    assert states[0] / psi0.max() == pytest.approx(psi0 / psi0.max(), abs=1e-5)


def test_shooting_method_e_max_limits_levels():
    x, _ = interior_grid(-8, 8, 800)
    V = harmonic(x, 1.0, 1.0)
    E, states = shooting_method.solve(x, V, 1.0, n_states=10, hbar=1.0, e_max=3.0)
    assert E == pytest.approx([0.5, 1.5, 2.5], rel=1e-6)
    assert states.shape == (3, len(x))
    E, states = shooting_method.solve(x, V, 1.0, n_states=10, hbar=1.0, e_max=0.1)
    assert E.shape == (0,) and states.shape == (0, len(x))


def test_shooting_method_mismatch_changes_sign_at_levels():
    x, _ = interior_grid(-40, 40, 4000)
    V = harmonic(x, 1.0, 1.0)
    signs = [np.sign(shooting_method.mismatch(E, x, V, 1.0, 1.0)) for E in (0.4, 0.6, 1.4, 1.6)]
    assert signs == [1, -1, -1, 1]


def test_shooting_method_warns_when_states_cannot_be_separated():
    x, _ = interior_grid(-10, 10, 1000)
    V = 0.5 * (np.abs(x) - 6) ** 2  # splitting ~ exp(-36), below floating-point resolution
    with pytest.warns(RuntimeWarning, match="nearly degenerate"):
        E, _ = shooting_method.solve(x, V, 1.0, n_states=2, hbar=1.0)
    assert E == pytest.approx([0.5, 0.5], abs=1e-4)


def test_shooting_method_rejects_too_coarse_grid():
    x, _ = interior_grid(-10, 10, 50)
    with pytest.raises(ValueError, match="too coarse"):
        shooting_method.solve(x, 100 * x**2, 1.0, hbar=1.0)


def test_numerical_solvers_reproduce_finite_well():
    width, depth = 2.0, 12.5
    exact, _ = finite_well.bound_states(width, depth, 1.0, 1.0)
    # cell-averaged walls (each edge cell gets the fraction of it inside the well);
    # a sharp wall on the grid would limit both methods to O(dx)
    x, dx = interior_grid(-8, 8, 3000)
    V = -depth * np.clip((width / 2 - np.abs(x)) / dx + 0.5, 0, 1)
    E_fd, _ = finite_difference.solve(x, V, 1.0, n_states=len(exact), hbar=1.0)
    E_sh, _ = shooting_method.solve(x, V, 1.0, n_states=len(exact), hbar=1.0, e_max=0.0)
    assert E_fd == pytest.approx(exact, abs=1e-3)
    assert E_sh == pytest.approx(exact, abs=1e-3)


def test_finite_well_potential_matches_centered_well():
    width, depth = 2.0, 12.5
    x = np.array([-1.5, -0.9, 0.0, 0.9, 1.5])
    # potentials.finite_well spans [0, width]; shifting by width/2 centers it
    assert finite_well_potential(x + width / 2, width, depth) == pytest.approx(
        [0, -depth, -depth, -depth, 0]
    )


# --- time evolution ---

import warnings

from qmkit.numerical import time_evolution as te
from qmkit.numerical.utils import eigensolve, uniform_grid


def test_eigensolve_layout_matches_finite_difference_solver():
    x, dx = interior_grid(-8, 8, 400)
    V = harmonic(x, 1.0, 1.0)
    E_ref, states_ref = finite_difference.solve(x, V, 1.0, n_states=5, hbar=1.0)
    E, states = eigensolve(finite_difference.hamiltonian(x, V, 1.0, hbar=1.0), 5, dx=dx)
    assert states.shape == (5, len(x))
    assert E == pytest.approx(E_ref)
    assert states == pytest.approx(states_ref, abs=1e-8)


def test_eigensolve_generalized_and_validation():
    H = np.array([[2.0, 0.5], [0.5, 1.0]])
    S = np.array([[1.0, 0.2], [0.2, 1.0]])
    E, c = eigensolve(H, overlap=S)
    for e, v in zip(E, c):
        assert H @ v == pytest.approx(e * S @ v)
    with pytest.raises(ValueError):
        eigensolve(H, 3)


def test_free_packet_spreading_split_step():
    x, dx = uniform_grid(-60, 60, 4096)
    sigma, p0 = 1.0, 2.0
    psi0 = te.gaussian_wavepacket(x, -10, sigma, p0, hbar=1.0)
    times, psi_t = te.split_step(
        psi0, x, np.zeros_like(x), 1.0, 0.01, 500, hbar=1.0, save_every=500
    )
    psi = psi_t[-1]
    prob = np.abs(psi) ** 2 * dx
    mean = np.sum(x * prob)
    width = np.sqrt(np.sum(x**2 * prob) - mean**2)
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


def test_propagators_warn_when_norm_is_not_conserved():
    x, _ = uniform_grid(-20, 20, 512)
    psi0 = te.gaussian_wavepacket(x, 0.0, 1.0, 0.0, hbar=1.0)
    V = harmonic(x, 1.0, 1.0)
    absorbing = V - 0.5j  # a complex V is non-unitary on purpose (split-step accepts it)
    with pytest.warns(RuntimeWarning, match="norm changed"):
        te.split_step(psi0, x, absorbing, 1.0, 0.01, 50, hbar=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        te.split_step(psi0, x, absorbing, 1.0, 0.01, 50, hbar=1.0, norm_tolerance=None)
        # a real V conserves the norm to round-off, so both stay silent
        te.split_step(psi0, x, V, 1.0, 0.01, 50, hbar=1.0)
        te.crank_nicolson(psi0, x, V, 1.0, 0.01, 50, hbar=1.0)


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


# --- variational / Rayleigh-Ritz ---

from qmkit.numerical import spectral_methods, variational


def test_variational_gaussian_bounds_quartic_ground_state():
    # H = p^2/2 + x^4; exact E0 = 0.667986, best Gaussian gives 0.681420
    x, _ = interior_grid(-6, 6, 4000)
    E, (a,) = variational.optimize(lambda x, a: np.exp(-a * x**2), [1.0], x, x**4, 1.0, hbar=1.0)
    assert E > 0.667986
    assert E == pytest.approx(0.681420, rel=1e-4)
    # E(a) = a/2 + 3/(16 a^2) is minimized at a = (3/4)^(1/3)
    assert a == pytest.approx(0.75 ** (1 / 3), rel=1e-3)


def test_rayleigh_ritz_box_basis_gives_converging_upper_bounds():
    # oscillator approximated in a basis of infinite-well states on [-L/2, L/2]
    L = 12.0
    x, _ = interior_grid(-L / 2, L / 2, 3000)
    V = harmonic(x, 1.0, 1.0)
    previous = np.inf
    for n_basis in (6, 12, 24):
        basis = np.array(
            [infinite_well.wavefunction(x + L / 2, n, L) for n in range(1, n_basis + 1)]
        )
        E, _ = variational.rayleigh_ritz(basis, x, V, 1.0, hbar=1.0)
        # an upper bound up to the O(dx^2) error of the gradient-based kinetic term
        assert E[0] >= 0.5 - 1e-5
        assert E[0] <= previous
        previous = E[0]
    assert previous == pytest.approx(0.5, abs=1e-5)


def test_sinc_dvr_converges_much_faster_than_finite_difference():
    x, _ = interior_grid(-8, 8, 100)
    V = harmonic(x, 1.0, 1.0)
    E_dvr, states = spectral_methods.sinc_dvr(x, V, 1.0, n_states=5, hbar=1.0)
    E_fd, _ = finite_difference.solve(x, V, 1.0, n_states=5, hbar=1.0)
    exact = np.arange(5) + 0.5
    assert E_dvr == pytest.approx(exact, abs=1e-8)
    assert np.max(np.abs(E_fd - exact)) > 1e-3
    assert np.sum(states[0] ** 2) * (x[1] - x[0]) == pytest.approx(1.0)


def test_oscillator_basis_reproduces_anharmonic_levels():
    lam = 0.1
    E_ho, _ = spectral_methods.oscillator_basis_solve(
        lambda x: 0.5 * x**2 + lam * x**4, 60, 1.0, 1.0, n_states=4, hbar=1.0
    )
    x, _ = interior_grid(-8, 8, 200)
    E_dvr, _ = spectral_methods.sinc_dvr(x, 0.5 * x**2 + lam * x**4, 1.0, n_states=4, hbar=1.0)
    assert E_ho == pytest.approx(E_dvr, abs=1e-8)
    assert E_ho[0] == pytest.approx(0.559146327, abs=1e-8)  # known value for lambda = 0.1


def test_oscillator_basis_is_exact_for_pure_oscillator():
    E, vecs = spectral_methods.oscillator_basis_solve(
        lambda x: 0.5 * x**2, 10, 1.0, 1.0, n_states=10, hbar=1.0
    )
    assert E == pytest.approx(np.arange(10) + 0.5)
