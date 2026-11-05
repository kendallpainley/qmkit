"""
Tests for qmkit.analytic modules -- assertions keyed to known textbook
results, not just "does it run."
"""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from qmkit.analytic import infinite_well
from qmkit.constants import ELECTRON_MASS, HBAR


def test_infinite_well_ground_state_energy():
    length = 1e-9  # 1 nm box
    e1 = infinite_well.energy(1, length, ELECTRON_MASS)
    expected = (np.pi**2 * HBAR**2) / (2 * ELECTRON_MASS * length**2)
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


def test_infinite_well_momentum_expectations():
    # <p> = 0 and <p^2> = 2 m E_n for stationary states
    length, n = 2.0, 3
    assert infinite_well.expectation_p(n) == 0.0
    assert infinite_well.expectation_p_squared(n, length, hbar=1.0) == pytest.approx(
        2 * 1.0 * infinite_well.energy(n, length, 1.0, hbar=1.0)
    )


def _grid_expectations(x, psi, hbar):
    dx = x[1] - x[0]
    dpsi = np.gradient(psi, dx)
    return {
        "x": np.real(trapezoid(np.conj(psi) * x * psi, x)),
        "x2": np.real(trapezoid(np.conj(psi) * x**2 * psi, x)),
        "p": np.real(trapezoid(np.conj(psi) * (-1j * hbar) * dpsi, x)),
        "p2": hbar**2 * trapezoid(np.abs(dpsi) ** 2, x),  # integrate by parts; psi = 0 at walls
    }


@pytest.mark.parametrize("t", [0.0, 0.13, 0.71])
def test_infinite_well_superposition_expectations_match_grid(t):
    length, mass, hbar = 1.0, 1.0, 1.0
    coeffs = {1: 0.6, 2: 0.8j * np.exp(0.3j), 3: 0.0}
    x = np.linspace(0, length, 20001)
    psi = infinite_well.superposition(x, t, coeffs, length, mass, hbar)
    numeric = _grid_expectations(x, psi, hbar)
    for obs in ("x", "x2", "p", "p2"):
        exact = infinite_well.superposition_expectation(obs, t, coeffs, length, mass, hbar)
        assert exact == pytest.approx(numeric[obs], abs=1e-5), obs


def test_infinite_well_position_oscillates_at_bohr_frequency():
    # <x>(t) for (psi_1 + psi_2)/sqrt2 oscillates at omega_21 with amplitude |x_12|
    length, mass, hbar = 1.0, 1.0, 1.0
    coeffs = {1: 1 / np.sqrt(2), 2: 1 / np.sqrt(2)}
    omega = (
        infinite_well.energy(2, length, mass, hbar) - infinite_well.energy(1, length, mass, hbar)
    ) / hbar
    t = np.linspace(0, 3, 50)
    x12 = infinite_well.matrix_element("x", 1, 2, length)
    expected = length / 2 + x12 * np.cos(omega * t)
    assert infinite_well.superposition_expectation(
        "x", t, coeffs, length, mass, hbar
    ) == pytest.approx(expected)
    assert x12 == pytest.approx(-16 * length / (9 * np.pi**2))


def test_infinite_well_revival():
    length, mass, hbar = 1.0, 1.0, 1.0
    coeffs = {1: 0.5, 2: 0.5, 3: 0.5j, 5: -0.5}
    T = infinite_well.revival_time(length, mass, hbar)
    x = np.linspace(0, length, 501)
    psi0 = infinite_well.superposition(x, 0.0, coeffs, length, mass, hbar)
    assert infinite_well.superposition(x, T, coeffs, length, mass, hbar) == pytest.approx(
        psi0, abs=1e-9
    )
    # half-way it is not a revival
    half = infinite_well.superposition(x, T / 3, coeffs, length, mass, hbar)
    assert np.max(np.abs(half - psi0)) > 0.1


def test_infinite_well_matrix_element_validation():
    with pytest.raises(ValueError):
        infinite_well.matrix_element("y", 1, 2, 1.0)
    with pytest.raises(ValueError):
        infinite_well.matrix_element("x", 0, 2, 1.0)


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
    assert trapezoid(psi**2, x) == pytest.approx(1.0, rel=1e-6)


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
        assert mean_x == pytest.approx(
            ho.coherent_state_mean_position(t, alpha, 1.0, 1.0, hbar=1.0), abs=1e-8
        )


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
        assert trapezoid(psi**2, x) == pytest.approx(1.0, rel=1e-6)
        assert np.max(np.abs(np.diff(psi))) < 0.01  # no jump at the walls


# --- delta potential ---

from qmkit.analytic import delta_potential


def test_delta_well_bound_state():
    alpha = 1.5
    assert delta_potential.bound_state_energy(alpha, 1.0, 1.0) == pytest.approx(-(alpha**2) / 2)
    x = np.linspace(-30, 30, 60001)
    psi = delta_potential.bound_state_wavefunction(x, alpha, 1.0, 1.0)
    assert trapezoid(psi**2, x) == pytest.approx(1.0, rel=1e-6)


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
    assert tunneling.step_transmission(E, 1.0) + tunneling.step_reflection(E, 1.0) == pytest.approx(
        np.ones(20)
    )


def test_rectangular_barrier_below_top_matches_sinh_formula():
    V0, a, E = 5.0, 1.2, 2.0
    kappa = np.sqrt(2 * (V0 - E))
    expected = 1 / (1 + V0**2 * np.sinh(kappa * a) ** 2 / (4 * E * (V0 - E)))
    assert tunneling.rectangular_barrier_transmission(E, V0, a, 1.0, 1.0) == pytest.approx(expected)


def test_rectangular_barrier_is_continuous_at_barrier_top():
    V0, a = 5.0, 1.2
    T = tunneling.rectangular_barrier_transmission(
        np.array([V0 - 1e-6, V0, V0 + 1e-6]), V0, a, 1.0, 1.0
    )
    assert T == pytest.approx(np.full(3, 1 / (1 + V0 * a**2 / 2)), rel=1e-5)


def test_rectangular_barrier_transmission_resonance():
    # above the barrier, T = 1 whenever k' a = n pi
    V0, a = 5.0, 1.0
    E = V0 + (2 * np.pi / a) ** 2 / 2
    assert tunneling.rectangular_barrier_transmission(E, V0, a, 1.0, 1.0) == pytest.approx(1.0)


def test_wkb_tunneling_matches_exact_for_thick_barrier():
    # for kappa*a >> 1, exact T ~ (16 E (V0-E)/V0^2) exp(-2 kappa a); WKB gives the exponent
    V0, a, E = 10.0, 3.0, 4.0
    exact = tunneling.rectangular_barrier_transmission(E, V0, a, 1.0, 1.0)
    wkb = tunneling.wkb_transmission(
        lambda x: V0 if 0 <= x <= a else 0.0, E, -1.0, a + 1.0, 1.0, 1.0
    )
    prefactor = 16 * E * (V0 - E) / V0**2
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
    expected = (
        infinite_well.wavefunction(np.array(0.3), 1, 1.0)
        * infinite_well.wavefunction(np.array(0.5), 2, 2.0)
        * infinite_well.wavefunction(np.array(1.1), 3, 3.0)
    )
    assert val == pytest.approx(expected)


# --- hydrogen atom ---

from scipy.integrate import quad

from qmkit.analytic import hydrogen_atom as hydrogen
from qmkit.constants import BOHR_RADIUS, ELECTRON_VOLT


def test_hydrogen_ground_state_is_minus_13_6_ev():
    assert hydrogen.energy(1) / ELECTRON_VOLT == pytest.approx(-13.6057, rel=1e-5)
    assert hydrogen.energy(1, Z=2) == pytest.approx(4 * hydrogen.energy(1))


def test_balmer_alpha_wavelength():
    # H-alpha (3 -> 2) is 656.1 nm for an infinitely heavy nucleus (656.3 nm with recoil)
    assert hydrogen.transition_wavelength(3, 2) == pytest.approx(656.1e-9, rel=1e-3)


@pytest.mark.parametrize("n,l", [(1, 0), (2, 0), (2, 1), (3, 2), (5, 3)])
def test_radial_functions_normalized_and_match_expectation_values(n, l):
    # work in units of a0 so quad's absolute tolerance is meaningful
    def P(r):
        return hydrogen.radial_probability_density(r, n, l, bohr_radius=1.0)

    norm, _ = quad(P, 0, 200, points=[n * n])
    mean_r, _ = quad(lambda r: r * P(r), 0, 200, points=[n * n])
    mean_inv_r, _ = quad(lambda r: P(r) / r, 0, 200, points=[n * n])
    assert norm == pytest.approx(1.0, rel=1e-8)
    assert mean_r == pytest.approx(hydrogen.expectation_r(n, l, bohr_radius=1.0), rel=1e-8)
    assert mean_inv_r == pytest.approx(hydrogen.expectation_inverse_r(n, bohr_radius=1.0), rel=1e-8)
    # SI units scale as expected
    assert hydrogen.expectation_r(n, l) == pytest.approx(
        BOHR_RADIUS * hydrogen.expectation_r(n, l, bohr_radius=1.0)
    )


def test_ground_state_radial_function_closed_form():
    r = np.linspace(0, 5 * BOHR_RADIUS, 20)
    expected = 2 * BOHR_RADIUS**-1.5 * np.exp(-r / BOHR_RADIUS)
    assert hydrogen.radial_wavefunction(r, 1, 0) == pytest.approx(expected)


def test_spherical_harmonics_closed_forms():
    theta, phi = 0.7, 1.9
    assert hydrogen.spherical_harmonic(0, 0, theta, phi) == pytest.approx(1 / np.sqrt(4 * np.pi))
    assert hydrogen.spherical_harmonic(1, 0, theta, phi) == pytest.approx(
        np.sqrt(3 / (4 * np.pi)) * np.cos(theta)
    )
    y11 = -np.sqrt(3 / (8 * np.pi)) * np.sin(theta) * np.exp(1j * phi)
    assert hydrogen.spherical_harmonic(1, 1, theta, phi) == pytest.approx(y11)


def test_hydrogen_rejects_invalid_quantum_numbers():
    with pytest.raises(ValueError):
        hydrogen.radial_wavefunction(1.0, 2, 2)
    with pytest.raises(ValueError):
        hydrogen.wavefunction(1.0, 0.0, 0.0, 2, 1, 2)


# --- angular momentum ---

from qmkit.analytic import angular_momentum as am


@pytest.mark.parametrize("j", [0.5, 1, 1.5, 2, 3.5])
def test_angular_momentum_algebra(j):
    Jx, Jy, Jz = am.angular_momentum_matrices(j, hbar=1.0)
    assert Jx @ Jy - Jy @ Jx == pytest.approx(1j * Jz)
    assert Jy @ Jz - Jz @ Jy == pytest.approx(1j * Jx)
    assert am.total_angular_momentum_squared(j, hbar=1.0) == pytest.approx(
        j * (j + 1) * np.eye(int(2 * j + 1))
    )


def test_spin_half_matrices_are_pauli():
    Sx, Sy, Sz = am.angular_momentum_matrices(0.5, hbar=1.0)
    assert Sx == pytest.approx(am.PAULI_X / 2)
    assert Sy == pytest.approx(am.PAULI_Y / 2)
    assert Sz == pytest.approx(am.PAULI_Z / 2)


def test_spinor_expectation_points_along_axis():
    theta, phi = 1.1, 2.3
    S = am.spin_expectation(am.spinor(theta, phi), hbar=1.0)
    n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    assert S == pytest.approx(n / 2)


def test_larmor_precession_follows_bloch_equation():
    # dS/dt = gamma S x B: a spin along +x in B along z precesses at omega = gamma B
    gamma, B = 2.0, np.array([0, 0, 1.5])
    omega = gamma * 1.5
    t = np.linspace(0, 3, 7)
    states = am.larmor_precession(am.spinor(np.pi / 2, 0), B, t, gamma)
    S = np.array([am.spin_expectation(s, hbar=1.0) for s in states])
    expected = 0.5 * np.column_stack([np.cos(omega * t), -np.sin(omega * t), np.zeros_like(t)])
    assert S == pytest.approx(expected, abs=1e-12)


def test_clebsch_gordan_two_spin_halves():
    s = 1 / np.sqrt(2)
    assert am.clebsch_gordan(0.5, 0.5, 0.5, -0.5, 1, 0) == pytest.approx(s)
    assert am.clebsch_gordan(0.5, -0.5, 0.5, 0.5, 0, 0) == pytest.approx(-s)
    assert am.clebsch_gordan(1, 1, 0.5, -0.5, 1.5, 0.5) == pytest.approx(np.sqrt(1 / 3))


def test_coupled_basis_is_orthonormal_and_diagonalizes_total_J2():
    j1, j2 = 1, 0.5
    basis = am.coupled_basis(j1, j2)
    U = np.array([v for _, _, v in basis]).T
    assert U.T @ U == pytest.approx(np.eye(6), abs=1e-12)
    J1 = am.angular_momentum_matrices(j1, hbar=1.0)
    J2 = am.angular_momentum_matrices(j2, hbar=1.0)
    Jtot = [np.kron(a, np.eye(2)) + np.kron(np.eye(3), b) for a, b in zip(J1, J2)]
    J2tot = sum(J @ J for J in Jtot)
    expected = np.diag([j * (j + 1) for j, _, _ in basis])
    assert U.T @ J2tot @ U == pytest.approx(expected, abs=1e-12)


# --- rigid rotor ---

from qmkit.analytic import rigid_rotor
from qmkit.constants import ATOMIC_MASS_UNIT


def test_rigid_rotor_levels_and_lines():
    I = 1.0
    assert [rigid_rotor.energy(J, I, hbar=1.0) for J in range(4)] == pytest.approx([0, 1, 3, 6])
    lines = rigid_rotor.transition_energies(5, I, hbar=1.0)
    assert np.diff(lines) == pytest.approx(np.ones(4))  # evenly spaced by 2B
    assert rigid_rotor.degeneracy(3) == 7


def test_carbon_monoxide_rotational_constant():
    # 12C16O: r_e = 112.8 pm, B ~ 1.93 cm^-1
    I = rigid_rotor.moment_of_inertia(12.0 * ATOMIC_MASS_UNIT, 15.995 * ATOMIC_MASS_UNIT, 112.8e-12)
    assert rigid_rotor.rotational_constant_wavenumber(I) == pytest.approx(1.93, rel=5e-3)


def test_thermal_population_peak():
    I = rigid_rotor.moment_of_inertia(12.0 * ATOMIC_MASS_UNIT, 15.995 * ATOMIC_MASS_UNIT, 112.8e-12)
    P = rigid_rotor.thermal_populations(60, I, 300.0)
    from qmkit.constants import BOLTZMANN

    J_peak = np.sqrt(BOLTZMANN * 300 / (2 * rigid_rotor.rotational_constant(I))) - 0.5
    assert P.sum() == pytest.approx(1.0)
    assert abs(np.argmax(P) - J_peak) < 1
