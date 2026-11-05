"""Tests for qmkit.potentials."""

import numpy as np
import pytest

from qmkit.constants import BOHR_RADIUS, ELECTRON_VOLT, RYDBERG_ENERGY_EV
from qmkit.potentials import coulomb, custom, harmonic, morse, periodic, square_well


def test_harmonic_and_anharmonic():
    x = np.array([-1.0, 0.0, 2.0])
    assert harmonic.harmonic(x, 2.0, 3.0) == pytest.approx(9 * x**2)
    assert harmonic.anharmonic(x, 2.0, 3.0, 0.5) == pytest.approx(9 * x**2 + 0.5 * x**4)


def test_coulomb_at_bohr_radius_is_two_rydberg():
    # V(a0) = -e^2/(4 pi eps0 a0) = -2 Ry
    assert coulomb.coulomb(BOHR_RADIUS) / ELECTRON_VOLT == pytest.approx(
        -2 * RYDBERG_ENERGY_EV, rel=1e-6
    )
    assert coulomb.yukawa(BOHR_RADIUS, 1e12) == pytest.approx(
        coulomb.coulomb(BOHR_RADIUS), rel=1e-9
    )


def test_morse_shape_and_levels():
    assert morse.morse(1.0, 4.0, 2.0, 1.0) == 0.0
    assert morse.morse(1e3, 4.0, 2.0, 1.0) == pytest.approx(4.0)
    # lambda = sqrt(2 m D)/(a hbar) = 10 -> 10 bound states, level spacing shrinks
    n_bound = morse.morse_num_bound_states(50.0, 1.0, 1.0, 1.0)
    assert n_bound == 10
    E = [morse.morse_energy(n, 50.0, 1.0, 1.0, 1.0) for n in range(n_bound)]
    assert np.all(np.diff(np.diff(E)) < 0)
    with pytest.raises(ValueError):
        morse.morse_energy(n_bound, 50.0, 1.0, 1.0, 1.0)


def test_finite_well_potential():
    x = np.array([-0.1, 0.0, 0.5, 1.0, 1.1])
    assert square_well.finite_well(x, 1.0, 3.0) == pytest.approx([0, -3, -3, -3, 0])


def test_kronig_penney_free_particle_limit_has_no_gaps():
    E = np.linspace(0.01, 50, 500)
    assert np.all(periodic.is_allowed(E, 1.0, 0.0, 1.0, 1.0))


def test_kronig_penney_gap_opens_at_zone_boundary():
    # the first gap starts at q a = pi, i.e. E = pi^2 / 2 (hbar = m = a = 1)
    E_edge = np.pi**2 / 2
    assert periodic.is_allowed(E_edge - 0.1, 1.0, 2.0, 1.0, 1.0)
    assert not periodic.is_allowed(E_edge + 0.1, 1.0, 2.0, 1.0, 1.0)
    assert np.isnan(periodic.crystal_momentum(E_edge + 0.1, 1.0, 2.0, 1.0, 1.0))


def test_kronig_penney_grid_has_correct_integrated_strength():
    x = np.linspace(-0.5, 4.5, 50001)
    V = periodic.kronig_penney(x, 1.0, 3.0)
    assert np.sum(V) * (x[1] - x[0]) == pytest.approx(5 * 3.0, rel=1e-3)


def test_custom_validation():
    x = np.linspace(0, 1, 5)
    assert custom.from_function(lambda x: 2 * x, x) == pytest.approx(2 * x)
    assert custom.from_function(lambda x: 1.0, x) == pytest.approx(np.ones(5))
    with pytest.raises(ValueError):
        custom.validate_potential(x, np.array([0, 1, np.inf, 0, 0]))
    with pytest.raises(ValueError):
        custom.validate_potential(x, np.zeros(4))
    V = custom.piecewise_constant(x, [0.25, 0.75], [5.0])
    assert V == pytest.approx([0, 5, 5, 0, 0])
