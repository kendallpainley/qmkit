"""
Tests for qmkit.perturbation: perturb systems with known exact solutions so
the perturbative result can be checked against the exact one.
"""

import numpy as np
import pytest

from qmkit.analytic import harmonic_oscillator as ho
from qmkit.numerical import finite_difference
from qmkit.numerical.utils import interior_grid
from qmkit.perturbation import time_dependent as td
from qmkit.perturbation import time_independent as ti
from qmkit.potentials.harmonic import harmonic

N_MAX = 40
E0 = np.array([ho.energy(n, 1.0, hbar=1.0) for n in range(N_MAX)])
X = ho.position_matrix(N_MAX, 1.0, 1.0, hbar=1.0)


def test_linear_perturbation_of_oscillator_is_exact_at_second_order():
    # H' = lambda x shifts every level by exactly -lambda^2 / 2 (hbar = m = omega = 1)
    lam = 0.3
    V = lam * X
    assert ti.first_order_energies(V)[:10] == pytest.approx(np.zeros(10))
    assert ti.second_order_energies(E0, V)[:10] == pytest.approx(np.full(10, -(lam**2) / 2))


def test_quartic_first_order_matches_textbook():
    # <n|x^4|n> = (3/4)(2n^2 + 2n + 1)
    V = X @ X @ X @ X
    n = np.arange(10)
    assert ti.first_order_energies(V)[:10] == pytest.approx(0.75 * (2 * n**2 + 2 * n + 1))


def test_quartic_perturbation_series_vs_numerics():
    lam = 0.01
    V = lam * (X @ X @ X @ X)
    pert = E0[:3] + ti.first_order_energies(V)[:3] + ti.second_order_energies(E0, V)[:3]
    x, _ = interior_grid(-10, 10, 3000)
    exact, _ = finite_difference.solve(
        x, harmonic(x, 1.0, 1.0) + lam * x**4, 1.0, n_states=3, hbar=1.0
    )
    # the residual is the third-order term, lambda^3 (3/16)(125n^4 + 250n^3 + 472n^2 + 347n + 111)
    n = np.arange(3)
    third = lam**3 * (3 / 16) * (125 * n**4 + 250 * n**3 + 472 * n**2 + 347 * n + 111)
    # (what remains after that is fourth order, well under the third-order term)
    assert np.all(np.abs(exact - pert - third) < 0.25 * third)


def test_first_order_state_correction_for_linear_perturbation():
    # exact ground state is the oscillator ground state displaced by -lambda:
    # |0> + lambda/sqrt(2) * (-1)|1> + O(lambda^2)
    c = ti.first_order_state_correction(E0, 0.1 * X, 0)
    assert c[1] == pytest.approx(-0.1 / np.sqrt(2))
    assert np.abs(c[2:]) == pytest.approx(np.zeros(N_MAX - 2), abs=1e-14)


def test_grid_matrix_elements_match_ladder_algebra():
    x, dx = interior_grid(-12, 12, 2400)
    _, states = finite_difference.solve(x, harmonic(x, 1.0, 1.0), 1.0, n_states=6, hbar=1.0)
    V_grid = ti.matrix_elements(states, x, dx)
    assert np.abs(V_grid) == pytest.approx(np.abs(X[:6, :6]), abs=1e-3)


def test_degenerate_perturbation_2d_oscillator():
    # 2D isotropic oscillator, H' = lambda x y. The first excited level
    # (|10>, |01>) splits by +/- lambda/2.
    n = 8
    x1 = ho.position_matrix(n, 1.0, 1.0, hbar=1.0)
    E0_2d = np.add.outer(np.arange(n), np.arange(n)).ravel() + 1.0
    lam = 0.05
    V = lam * np.kron(x1, x1)
    first_excited = 1 * n + 0  # index of |1, 0>
    with pytest.raises(ValueError):
        ti.second_order_energy(E0_2d, V, first_excited)
    idx, shifts, _ = ti.degenerate_first_order(E0_2d, V, first_excited)
    assert sorted(idx) == [1, n]
    assert shifts == pytest.approx([-lam / 2, lam / 2])
    # exact normal-mode frequencies sqrt(1 +/- lambda)
    exact = np.array(
        [
            1.5 * np.sqrt(1 - lam) + 0.5 * np.sqrt(1 + lam),
            0.5 * np.sqrt(1 - lam) + 1.5 * np.sqrt(1 + lam),
        ]
    )
    assert 2.0 + shifts == pytest.approx(exact, abs=lam**2)


# --- time-dependent ---


def test_first_order_amplitude_matches_closed_form():
    t = np.linspace(0, 20, 4001)
    V, w = 0.01, 0.7
    c = td.first_order_amplitude(t, np.full_like(t, V), w, hbar=1.0)
    assert np.abs(c) ** 2 == pytest.approx(
        td.constant_perturbation_probability(t, V, w, hbar=1.0), rel=1e-5, abs=1e-12
    )


def test_rabi_formula_matches_direct_propagation():
    Omega, Delta = 1.3, 0.6
    t = np.linspace(0, 10, 41)
    H = td.rabi_hamiltonian(Omega, Delta, hbar=1.0)
    psi = td.propagate(lambda _: H, np.array([1, 0]), t, hbar=1.0)
    assert np.abs(psi[:, 1]) ** 2 == pytest.approx(td.rabi_probability(t, Omega, Delta), abs=1e-12)


def test_weak_resonant_drive_agrees_with_first_order_theory():
    # with coupling hbar*Omega/2 at resonance, first-order P = (Omega t / 2)^2
    Omega, t = 0.01, np.linspace(0, 5, 11)
    assert td.rabi_probability(t, Omega) == pytest.approx(
        td.constant_perturbation_probability(t, Omega / 2, 0.0, hbar=1.0), rel=1e-3
    )


def _driven_two_level(eps=0.05, w=1.0):
    H0 = np.diag([0.0, 1.0])
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    return H0, lambda t: eps * np.cos(w * t) * sx


def test_interaction_picture_phases():
    H0, V = _driven_two_level()
    V_I = td.interaction_picture(H0, V, hbar=1.0)
    t = 0.9
    # (V_I)_10 = V_10 e^(i omega_10 t) with omega_10 = 1
    assert V_I(t)[1, 0] == pytest.approx(V(t)[1, 0] * np.exp(1j * t))
    assert V_I(0.0) == pytest.approx(V(0.0))


def test_dyson_first_order_term_matches_first_order_amplitude():
    H0, V = _driven_two_level()
    times = np.linspace(0, 20, 4001)
    terms = td.dyson_series(
        td.interaction_picture(H0, V, hbar=1.0), times, 1, hbar=1.0, return_terms=True
    )
    c1 = td.first_order_amplitude(times, 0.05 * np.cos(times), 1.0, hbar=1.0)
    assert terms[1][:, 1, 0] == pytest.approx(c1)


def test_dyson_series_converges_to_exact_evolution():
    H0, V = _driven_two_level()
    times = np.linspace(0, 20, 4001)
    psi = td.propagate(
        lambda t: H0 + V(t), np.array([1, 0], dtype=complex), times, hbar=1.0, substeps=4
    )
    # move the exact state to the interaction picture: |psi_I> = e^(i H0 t) |psi>
    psi_I = np.exp(1j * np.outer(times, np.diag(H0))) * psi
    V_I = td.interaction_picture(H0, V, hbar=1.0)
    errors = [
        np.max(np.abs(td.dyson_series(V_I, times, k, hbar=1.0)[:, :, 0] - psi_I)) for k in range(5)
    ]
    assert all(e1 < e0 for e0, e1 in zip(errors, errors[1:]))
    assert errors[-1] < 1e-3


def test_dyson_series_validates_input():
    H0, V = _driven_two_level()
    V_I = td.interaction_picture(H0, V, hbar=1.0)
    with pytest.raises(ValueError):
        td.dyson_series(V_I, np.linspace(1, 2, 5), 1, hbar=1.0)
    with pytest.raises(ValueError):
        td.dyson_series(V_I, np.linspace(0, 2, 5), -1, hbar=1.0)


def test_fermi_golden_rule_rate():
    assert td.fermi_golden_rule_rate(0.1, 3.0, hbar=1.0) == pytest.approx(2 * np.pi * 0.01 * 3.0)
