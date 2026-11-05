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
