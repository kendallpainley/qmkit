"""Tests for qmkit.scattering."""

import numpy as np
import pytest

from qmkit.scattering import born_approximation as born
from qmkit.scattering import partial_waves as pw
from qmkit.scattering import resonances


def test_born_numerical_matches_yukawa_closed_form():
    beta, mu = -0.5, 1.2
    q = np.array([0.0, 0.3, 1.0, 4.0])
    numeric = born.central_amplitude(lambda r: beta * np.exp(-mu * r) / r, q, 1.0, 60.0, hbar=1.0)
    assert numeric == pytest.approx(born.yukawa_amplitude(q, beta, mu, 1.0, hbar=1.0), rel=1e-7)


def test_yukawa_tends_to_rutherford():
    k, beta = 2.0, 1.0
    theta = np.linspace(0.3, 3.0, 10)
    f = born.yukawa_amplitude(born.momentum_transfer(k, theta), beta, 1e-6, 1.0, hbar=1.0)
    assert born.differential_cross_section(f) == pytest.approx(
        born.rutherford_cross_section(theta, k, beta, 1.0, hbar=1.0), rel=1e-8
    )


def test_hard_sphere_low_energy_cross_section_is_four_pi_a_squared():
    a, k = 1.0, 1e-3
    deltas = pw.hard_sphere_phase_shifts(k, a, 3)
    assert deltas[0] == pytest.approx(-k * a, rel=1e-6)
    assert pw.total_cross_section(k, deltas) == pytest.approx(4 * np.pi * a**2, rel=1e-5)


def test_hard_sphere_high_energy_limit_is_twice_geometric():
    # sigma -> 2 pi a^2 (shadow scattering doubles the geometric area), slowly, as (ka)^(-2/3)
    a = 1.0
    sigmas = [
        pw.total_cross_section(k, pw.hard_sphere_phase_shifts(k, a, int(k + 60)))
        for k in (20.0, 60.0, 200.0)
    ]
    assert np.all(np.diff(sigmas) < 0)
    assert sigmas[-1] == pytest.approx(2 * np.pi * a**2, rel=0.04)


def test_optical_theorem():
    k = 1.7
    deltas = np.array([0.8, -0.3, 0.2, 0.05])
    f0 = pw.amplitude(0.0, k, deltas)
    assert pw.total_cross_section(k, deltas) == pytest.approx(4 * np.pi / k * f0.imag)
    theta = np.linspace(0, np.pi, 4001)
    sigma_int = born.total_cross_section(theta, np.abs(pw.amplitude(theta, k, deltas)) ** 2)
    assert sigma_int == pytest.approx(pw.total_cross_section(k, deltas), rel=1e-6)


def test_numerical_phase_shift_square_well_s_wave():
    # attractive square well: tan(ka + delta0) = (k/K) tan(Ka), K = sqrt(k^2 + 2 m V0 / hbar^2)
    V0, a, k = 2.0, 1.0, 0.8
    K = np.sqrt(k**2 + 2 * V0)
    exact = np.arctan(k / K * np.tan(K * a)) - k * a
    exact = (exact + np.pi / 2) % np.pi - np.pi / 2
    numeric = pw.phase_shift(lambda r: -V0 if r < a else 0.0, k, 0, 3.0, 1.0, hbar=1.0)
    assert numeric == pytest.approx(exact, abs=1e-6)


def test_numerical_phase_shifts_match_hard_sphere_limit():
    # a tall barrier approaches the hard sphere
    k, a = 1.0, 1.0
    deltas = pw.phase_shifts(lambda r: 5e3 if r < a else 0.0, k, 2, 2.0, 1.0, hbar=1.0)
    assert deltas == pytest.approx(pw.hard_sphere_phase_shifts(k, a, 2), abs=0.03)


def test_numerical_phase_shift_weak_potential_matches_born():
    # weak potential: delta_0 ~ -(2m k / hbar^2) integral V(r) j0(kr)^2 r^2 dr
    from scipy.integrate import quad

    k, g = 1.0, 0.01
    V = lambda r: g * np.exp(-(r**2))  # noqa: E731
    born_delta = -2 * k * quad(lambda r: V(r) * (np.sin(k * r) / (k * r)) ** 2 * r**2, 0, 10)[0]
    assert pw.phase_shift(V, k, 0, 8.0, 1.0, hbar=1.0) == pytest.approx(born_delta, rel=0.02)


def test_breit_wigner_phase_shift_and_recovery():
    E = np.linspace(1.0, 3.0, 2001)
    E_R, Gamma = 2.0, 0.1
    delta = resonances.resonance_phase_shift(E, E_R, Gamma)
    assert resonances.resonance_phase_shift(E_R, E_R, Gamma) == pytest.approx(np.pi / 2)
    assert delta[0] < 0.1 and delta[-1] > np.pi - 0.1
    E_fit, G_fit = resonances.find_resonance(E, np.angle(np.exp(1j * delta)) % np.pi)
    assert E_fit == pytest.approx(E_R, abs=1e-4)
    assert G_fit == pytest.approx(Gamma, rel=1e-3)
    # unitarity limit at the peak
    k = 1.3
    assert resonances.breit_wigner_cross_section(E_R, E_R, Gamma, k, l=1) == pytest.approx(
        12 * np.pi / k**2
    )
