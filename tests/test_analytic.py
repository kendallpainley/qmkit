"""
Tests for qmkit.analytic modules -- assertions keyed to known textbook
results, not just "does it run."
"""
import numpy as np
import pytest
from scipy.integrate import trapezoid

from qmkit.analytic import infinite_well
from qmkit.constants import HBAR, ELECTRON_MASS


def test_infinite_well_ground_state_energy():
    length = 1e-9  # 1 nm box
    e1 = infinite_well.energy(1, length, ELECTRON_MASS)
    expected = (np.pi ** 2 * HBAR ** 2) / (2 * ELECTRON_MASS * length ** 2)
    assert e1 == pytest.approx(expected)


def test_infinite_well_energy_scales_with_n_squared():
    length = 1e-9
    e1 = infinite_well.energy(1, length, ELECTRON_MASS)
    e2 = infinite_well.energy(2, length, ELECTRON_MASS)
    assert e2 == pytest.approx(4 * e1)


def test_infinite_well_wavefunction_is_normalized():
    length = 1.0
    x = np.linspace(0, length, 10000)
    psi = infinite_well.wavefunction(x, n=1, length=length)
    norm = trapezoid(np.abs(psi) ** 2, x)
    assert norm == pytest.approx(1.0, rel=1e-3)


def test_infinite_well_wavefunctions_are_orthogonal():
    length = 1.0
    x = np.linspace(0, length, 10000)
    psi1 = infinite_well.wavefunction(x, n=1, length=length)
    psi2 = infinite_well.wavefunction(x, n=2, length=length)
    overlap = trapezoid(psi1 * psi2, x)
    assert overlap == pytest.approx(0.0, abs=1e-3)


def test_infinite_well_energy_rejects_invalid_n():
    with pytest.raises(ValueError):
        infinite_well.energy(0, 1.0, ELECTRON_MASS)


# --- harmonic oscillator (natural units hbar = m = omega = 1 unless noted) ---

from qmkit.analytic import harmonic_oscillator as ho


def test_oscillator_zero_point_energy():
    omega = 2.5e14
    assert ho.energy(0, omega) == pytest.approx(HBAR * omega / 2)


def test_oscillator_wavefunctions_are_orthonormal():
    x = np.linspace(-15, 15, 6001)
    psis = np.array([ho.wavefunction(x, n, 1.0, 1.0, hbar=1.0) for n in range(8)])
    overlaps = trapezoid(psis[:, None, :] * psis[None, :, :], x, axis=-1)
    assert overlaps == pytest.approx(np.eye(8), abs=1e-8)


def test_oscillator_high_n_wavefunction_is_finite_and_normalized():
    x = np.linspace(-40, 40, 20001)
    psi = ho.wavefunction(x, 300, 1.0, 1.0, hbar=1.0)
    assert np.all(np.isfinite(psi))
    assert trapezoid(psi ** 2, x) == pytest.approx(1.0, rel=1e-6)


def test_ladder_operator_commutator_is_identity_below_truncation():
    a = ho.lowering_operator(20)
    comm = a @ a.T - a.T @ a
    assert np.diag(comm)[:-1] == pytest.approx(np.ones(19))


def test_position_momentum_commutator_matrix():
    n_max = 30
    X = ho.position_matrix(n_max, 1.0, 1.0, hbar=1.0)
    P = ho.momentum_matrix(n_max, 1.0, 1.0, hbar=1.0)
    comm = X @ P - P @ X
    assert comm[:-1, :-1] == pytest.approx(1j * np.eye(n_max - 1), abs=1e-12)


def test_coherent_state_matches_number_basis_expansion():
    alpha, t = 1.3 - 0.7j, 0.9
    x = np.linspace(-10, 10, 2001)
    c = ho.coherent_state_coefficients(alpha, 60)
    series = sum(
        c[n] * ho.wavefunction(x, n, 1.0, 1.0, hbar=1.0) * np.exp(-1j * (n + 0.5) * t)
        for n in range(60)
    )
    closed = ho.coherent_state(x, t, alpha, 1.0, 1.0, hbar=1.0)
    assert closed == pytest.approx(series, abs=1e-10)


def test_coherent_state_follows_classical_trajectory():
    alpha = 2.0
    x = np.linspace(-12, 12, 4001)
    for t in [0.0, 0.7, 2.1]:
        psi = ho.coherent_state(x, t, alpha, 1.0, 1.0, hbar=1.0)
        mean_x = trapezoid(x * np.abs(psi) ** 2, x)
        assert mean_x == pytest.approx(ho.coherent_state_mean_position(t, alpha, 1.0, 1.0, hbar=1.0), abs=1e-8)


# --- finite square well ---

from qmkit.analytic import finite_well


def test_finite_well_bound_state_count_and_parity():
    # z0 = 5 gives 1 + floor(10/pi) = 4 bound states
    width, mass, hbar = 2.0, 1.0, 1.0
    depth = 12.5  # z0 = a sqrt(2 m V0) / hbar = 1 * 5 = 5
    energies, parities = finite_well.bound_states(width, depth, mass, hbar)
    assert finite_well.num_bound_states(width, depth, mass, hbar) == 4
    assert len(energies) == 4
    assert parities == ["even", "odd", "even", "odd"]
    assert np.all((energies > -depth) & (energies < 0))


def test_finite_well_approaches_infinite_well_when_deep():
    width, mass, hbar = 1.0, 1.0, 1.0
    depth = 1e6
    energies, _ = finite_well.bound_states(width, depth, mass, hbar)
    from_bottom = energies[:3] + depth
    infinite = np.array([(n * np.pi) ** 2 / 2 for n in (1, 2, 3)])
    assert from_bottom == pytest.approx(infinite, rel=3e-3)


def test_finite_well_wavefunctions_normalized_and_continuous():
    width, depth = 2.0, 12.5
    energies, parities = finite_well.bound_states(width, depth, 1.0, 1.0)
    x = np.linspace(-15, 15, 30001)
    for E, p in zip(energies, parities):
        psi = finite_well.wavefunction(x, E, p, width, depth, 1.0, 1.0)
        assert trapezoid(psi ** 2, x) == pytest.approx(1.0, rel=1e-6)
        assert np.max(np.abs(np.diff(psi))) < 0.01  # no jump at the walls


# --- delta potential ---

from qmkit.analytic import delta_potential


def test_delta_well_bound_state():
    alpha = 1.5
    assert delta_potential.bound_state_energy(alpha, 1.0, 1.0) == pytest.approx(-alpha ** 2 / 2)
    x = np.linspace(-30, 30, 60001)
    psi = delta_potential.bound_state_wavefunction(x, alpha, 1.0, 1.0)
    assert trapezoid(psi ** 2, x) == pytest.approx(1.0, rel=1e-6)


def test_delta_scattering_conserves_probability():
    E = np.linspace(0.01, 10, 50)
    T = delta_potential.transmission(E, 1.0, 1.0, 1.0)
    R = delta_potential.reflection(E, 1.0, 1.0, 1.0)
    assert T + R == pytest.approx(np.ones_like(E))
    # half transmission at E = m alpha^2 / (2 hbar^2)
    assert delta_potential.transmission(0.5, 1.0, 1.0, 1.0) == pytest.approx(0.5)


# --- tunneling ---

from qmkit.analytic import tunneling


def test_step_transmission_limits():
    assert tunneling.step_transmission(0.5, 1.0) == 0.0
    assert tunneling.step_transmission(1e6, 1.0) == pytest.approx(1.0, abs=1e-6)
    E = np.linspace(1.01, 5, 20)
    assert tunneling.step_transmission(E, 1.0) + tunneling.step_reflection(E, 1.0) == pytest.approx(np.ones(20))


def test_rectangular_barrier_below_top_matches_sinh_formula():
    V0, a, E = 5.0, 1.2, 2.0
    kappa = np.sqrt(2 * (V0 - E))
    expected = 1 / (1 + V0 ** 2 * np.sinh(kappa * a) ** 2 / (4 * E * (V0 - E)))
    assert tunneling.rectangular_barrier_transmission(E, V0, a, 1.0, 1.0) == pytest.approx(expected)


def test_rectangular_barrier_is_continuous_at_barrier_top():
    V0, a = 5.0, 1.2
    T = tunneling.rectangular_barrier_transmission(np.array([V0 - 1e-6, V0, V0 + 1e-6]), V0, a, 1.0, 1.0)
    assert T == pytest.approx(np.full(3, 1 / (1 + V0 * a ** 2 / 2)), rel=1e-5)


def test_rectangular_barrier_transmission_resonance():
    # above the barrier, T = 1 whenever k' a = n pi
    V0, a = 5.0, 1.0
    E = V0 + (2 * np.pi / a) ** 2 / 2
    assert tunneling.rectangular_barrier_transmission(E, V0, a, 1.0, 1.0) == pytest.approx(1.0)


def test_wkb_tunneling_matches_exact_for_thick_barrier():
    # for kappa*a >> 1, exact T ~ (16 E (V0-E)/V0^2) exp(-2 kappa a); WKB gives the exponent
    V0, a, E = 10.0, 3.0, 4.0
    exact = tunneling.rectangular_barrier_transmission(E, V0, a, 1.0, 1.0)
    wkb = tunneling.wkb_transmission(lambda x: V0 if 0 <= x <= a else 0.0, E, -1.0, a + 1.0, 1.0, 1.0)
    prefactor = 16 * E * (V0 - E) / V0 ** 2
    assert exact == pytest.approx(prefactor * wkb, rel=1e-6)


# --- 3D box ---

from qmkit.analytic import infinite_well_3d


def test_cubic_box_degeneracies():
    levels = infinite_well_3d.energy_levels((1.0, 1.0, 1.0), ELECTRON_MASS, n_max=4)
    degeneracies = [len(states) for _, states in levels[:6]]
    # (111), (112)x3, (122)x3, (113)x3, (222), (123)x6
    assert degeneracies == [1, 3, 3, 3, 1, 6]
    E111 = infinite_well_3d.energy(1, 1, 1, (1.0, 1.0, 1.0), ELECTRON_MASS)
    assert levels[0][0] == pytest.approx(3 * infinite_well.energy(1, 1.0, ELECTRON_MASS))
    assert levels[0][0] == pytest.approx(E111)


def test_box_wavefunction_is_product_of_1d_states():
    L = (1.0, 2.0, 3.0)
    val = infinite_well_3d.wavefunction(0.3, 0.5, 1.1, 1, 2, 3, L)
    expected = (infinite_well.wavefunction(np.array(0.3), 1, 1.0)
                * infinite_well.wavefunction(np.array(0.5), 2, 2.0)
                * infinite_well.wavefunction(np.array(1.1), 3, 3.0))
    assert val == pytest.approx(expected)
