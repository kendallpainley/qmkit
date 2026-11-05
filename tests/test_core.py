"""Tests for qmkit.core."""
import numpy as np
import pytest

from qmkit.analytic import harmonic_oscillator as ho
from qmkit.core import operators, states
from qmkit.numerical.utils import uniform_grid


def test_ground_state_saturates_uncertainty_bound():
    x, dx = uniform_grid(-10, 10, 4001)
    psi = ho.wavefunction(x, 0, 1.0, 1.0, hbar=1.0).astype(complex)
    X = operators.position_operator_matrix(x)
    P = operators.momentum_operator_matrix(x, hbar=1.0)
    product = operators.uncertainty(psi, X, dx) * operators.uncertainty(psi, P, dx)
    assert product == pytest.approx(0.5, rel=1e-4)


def test_canonical_commutator_on_smooth_state():
    x, dx = uniform_grid(-10, 10, 4001)
    psi = ho.wavefunction(x, 1, 1.0, 1.0, hbar=1.0).astype(complex)
    C = operators.commutator(operators.position_operator_matrix(x), operators.momentum_operator_matrix(x, 1.0))
    interior = slice(100, -100)
    assert (C @ psi)[interior] == pytest.approx(1j * psi[interior], abs=1e-4)


def test_plane_wave_probability_current():
    x, dx = uniform_grid(0, 10, 10001)
    k, mass, hbar = 2.0, 1.0, 1.0
    psi = np.exp(1j * k * x)
    J = states.probability_current(psi, dx, mass, hbar)
    assert J[1:-1] == pytest.approx(np.full(len(x) - 2, hbar * k / mass), rel=1e-5)


def test_real_state_has_no_current():
    x, dx = uniform_grid(-5, 5, 1001)
    J = states.probability_current(ho.wavefunction(x, 2, 1.0, 1.0, 1.0), dx, 1.0, 1.0)
    assert J == pytest.approx(np.zeros_like(x))


# --- density matrices ---

from qmkit.core import density_matrix as dm
from qmkit.many_body.two_particle_systems import BELL_STATES


def test_pure_and_maximally_mixed_states():
    up = np.array([1, 0])
    rho_pure = dm.pure_state(up)
    rho_mixed = dm.mixed_state([0.5, 0.5], [up, np.array([0, 1])])
    assert dm.is_valid(rho_pure) and dm.is_valid(rho_mixed)
    assert dm.purity(rho_pure) == pytest.approx(1.0)
    assert dm.purity(rho_mixed) == pytest.approx(0.5)
    assert dm.von_neumann_entropy(rho_pure) == pytest.approx(0.0, abs=1e-12)
    assert dm.von_neumann_entropy(rho_mixed, base=2) == pytest.approx(1.0)


def test_partial_trace_of_bell_state_is_maximally_mixed():
    rho = dm.pure_state(BELL_STATES["psi_minus"])
    for keep in ([0], [1]):
        assert dm.partial_trace(rho, [2, 2], keep) == pytest.approx(np.eye(2) / 2)


def test_partial_trace_of_product_state_three_parties():
    rng = np.random.default_rng(0)
    vecs = [v / np.linalg.norm(v) for v in (rng.normal(size=2) + 1j * rng.normal(size=2),
                                             rng.normal(size=3), rng.normal(size=2))]
    psi = np.kron(np.kron(vecs[0], vecs[1]), vecs[2])
    rho = dm.pure_state(psi)
    assert dm.partial_trace(rho, [2, 3, 2], [1]) == pytest.approx(dm.pure_state(vecs[1]))
    assert dm.partial_trace(rho, [2, 3, 2], [0, 2]) == pytest.approx(dm.pure_state(np.kron(vecs[0], vecs[2])))


def test_invalid_density_matrix_detected():
    assert not dm.is_valid(np.array([[1.2, 0], [0, -0.2]]))


# --- basis changes ---

from qmkit.core import basis


def test_gaussian_momentum_space_width_and_norm():
    x, dx = uniform_grid(-30, 30, 2048)
    sigma, p0 = 1.3, 2.0
    psi = (2 * np.pi * sigma ** 2) ** -0.25 * np.exp(-(x - 4) ** 2 / (4 * sigma ** 2) + 1j * p0 * x)
    p, phi = basis.position_to_momentum(psi, x, hbar=1.0)
    dp = p[1] - p[0]
    prob = np.abs(phi) ** 2
    assert np.sum(prob) * dp == pytest.approx(1.0, rel=1e-10)
    mean_p = np.sum(p * prob) * dp
    width_p = np.sqrt(np.sum(p ** 2 * prob) * dp - mean_p ** 2)
    assert mean_p == pytest.approx(p0, rel=1e-8)
    assert width_p == pytest.approx(1 / (2 * sigma), rel=1e-8)  # minimum uncertainty


def test_momentum_space_matches_analytic_transform():
    # phi(p) of a centered Gaussian is a real Gaussian with width 1/(2 sigma)
    x, _ = uniform_grid(-20, 20, 1024)
    sigma = 1.0
    psi = (2 * np.pi * sigma ** 2) ** -0.25 * np.exp(-x ** 2 / (4 * sigma ** 2))
    p, phi = basis.position_to_momentum(psi, x, hbar=1.0)
    s_p = 1 / (2 * sigma)
    expected = (2 * np.pi * s_p ** 2) ** -0.25 * np.exp(-p ** 2 / (4 * s_p ** 2))
    assert phi == pytest.approx(expected, abs=1e-10)


def test_basis_round_trip():
    x, _ = uniform_grid(-10, 10, 512)
    psi = ho.wavefunction(x, 3, 1.0, 1.0, hbar=1.0) * np.exp(0.5j * x)
    p, phi = basis.position_to_momentum(psi, x, hbar=1.0)
    assert basis.momentum_to_position(phi, p, x, hbar=1.0) == pytest.approx(psi, abs=1e-12)


# --- symmetry ---

from qmkit.analytic import angular_momentum as am
from qmkit.core import symmetry


def test_oscillator_states_alternate_parity():
    x, _ = uniform_grid(-8, 8, 801)
    parities = [symmetry.parity_eigenvalue(ho.wavefunction(x, n, 1.0, 1.0, 1.0), x) for n in range(5)]
    assert parities == [1, -1, 1, -1, 1]
    assert symmetry.parity_eigenvalue(ho.wavefunction(x, 0, 1.0, 1.0, 1.0) + ho.wavefunction(x, 1, 1.0, 1.0, 1.0), x) is None


def test_translation_shifts_wavefunction():
    x, _ = uniform_grid(-20, 20, 1024)
    psi = ho.wavefunction(x, 1, 1.0, 1.0, 1.0)
    shifted = symmetry.translate(psi, x, 3.0)
    assert shifted == pytest.approx(ho.wavefunction(x - 3.0, 1, 1.0, 1.0, 1.0), abs=1e-10)


def test_spin_half_rotation_by_2pi_is_minus_one():
    J = am.angular_momentum_matrices(0.5, hbar=1.0)
    assert symmetry.rotation_operator(J, [0, 0, 1], 2 * np.pi, hbar=1.0) == pytest.approx(-np.eye(2))
    J1 = am.angular_momentum_matrices(1, hbar=1.0)
    assert symmetry.rotation_operator(J1, [1, 1, 0], 2 * np.pi, hbar=1.0) == pytest.approx(np.eye(3), abs=1e-12)


def test_rotation_maps_spin_up_to_spin_along_x():
    J = am.angular_momentum_matrices(0.5, hbar=1.0)
    R = symmetry.rotation_operator(J, [0, 1, 0], np.pi / 2, hbar=1.0)
    assert am.spin_expectation(R @ am.SPIN_UP, hbar=1.0) == pytest.approx([0.5, 0, 0], abs=1e-12)


# --- symbolic ---

import sympy as sp

from qmkit.core import symbolic


def test_symbolic_canonical_commutator():
    f = sp.Function("f")(symbolic.x)
    assert sp.simplify(symbolic.commutator(symbolic.X, symbolic.P, f) - sp.I * symbolic.hbar * f) == 0


def test_symbolic_commutator_of_x_squared_with_p():
    f = sp.Function("f")(symbolic.x)
    X2 = symbolic.compose(symbolic.X, symbolic.X)
    assert sp.simplify(symbolic.commutator(X2, symbolic.P, f) - 2 * sp.I * symbolic.hbar * symbolic.x * f) == 0


def test_symbolic_infinite_well_x_squared_matches_numeric_module():
    from qmkit.analytic import infinite_well
    L = sp.Symbol("L", positive=True)
    n = 3
    psi = sp.sqrt(2 / L) * sp.sin(n * sp.pi * symbolic.x / L)
    x2 = symbolic.expectation_value(psi, symbolic.compose(symbolic.X, symbolic.X), (0, L))
    assert float(x2.subs(L, 2.0)) == pytest.approx(infinite_well.expectation_x_squared(n, 2.0))


def test_symbolic_variational_gaussian_gives_exact_oscillator_ground_state():
    a = sp.Symbol("a", positive=True)
    w = sp.Symbol("omega", positive=True)
    psi = sp.exp(-a * symbolic.x ** 2)
    V = symbolic.m * w ** 2 * symbolic.x ** 2 / 2
    E, a_best = symbolic.variational_minimum(psi, V, a, (-sp.oo, sp.oo))
    assert sp.simplify(E - symbolic.hbar * w / 2) == 0
    assert sp.simplify(a_best - symbolic.m * w / (2 * symbolic.hbar)) == 0
