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
