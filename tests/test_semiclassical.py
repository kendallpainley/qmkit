"""Tests for qmkit.semiclassical."""
import numpy as np
import pytest

from qmkit.semiclassical import wkb


def test_wkb_is_exact_for_harmonic_oscillator():
    E = wkb.quantized_energies(lambda x: 0.5 * x ** 2, -10, 10, 1.0, n_states=5, hbar=1.0)
    assert E == pytest.approx(np.arange(5) + 0.5, rel=1e-6)


def test_wkb_quartic_oscillator_improves_with_n():
    # H = p^2/2 + x^4: exact levels from high-accuracy numerics
    exact = np.array([0.667986, 2.393644, 4.696795, 7.335730, 10.244308])
    E = wkb.quantized_energies(lambda x: x ** 4, -3, 3, 1.0, n_states=5, hbar=1.0)
    rel_err = np.abs(E - exact) / exact
    assert rel_err[-1] < rel_err[0]
    assert rel_err[-1] < 3e-3


def test_turning_points_of_oscillator():
    pts = wkb.turning_points(lambda x: x ** 2, 4.0, -5, 5)
    assert pts == pytest.approx([-2.0, 2.0])


from qmkit.semiclassical import bohr_sommerfeld


def test_bohr_sommerfeld_oscillator_with_and_without_maslov_index():
    V = lambda x: 0.5 * x ** 2  # noqa: E731
    modern = bohr_sommerfeld.quantized_energies(V, -10, 10, 1.0, n_states=4, hbar=1.0)
    old = bohr_sommerfeld.quantized_energies(V, -10, 10, 1.0, n_states=4, hbar=1.0, maslov_index=0)
    assert modern == pytest.approx(np.arange(4) + 0.5, rel=1e-6)
    assert old == pytest.approx(np.arange(1, 5), rel=1e-6)  # E = n hbar omega, no zero-point energy


def test_closed_orbit_action_of_oscillator():
    # area of the phase-space ellipse = 2 pi E / omega
    S = bohr_sommerfeld.closed_orbit_action(lambda x: 0.5 * x ** 2, 3.0, -10, 10, 1.0)
    assert S == pytest.approx(2 * np.pi * 3.0, rel=1e-8)
