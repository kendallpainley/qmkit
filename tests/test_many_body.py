"""Tests for qmkit.many_body."""

import numpy as np
import pytest

from qmkit.analytic import infinite_well
from qmkit.many_body import identical_particles as ip
from qmkit.many_body import two_particle_systems as tps
from qmkit.numerical.utils import interior_grid


def test_bell_states_are_maximally_entangled_and_orthonormal():
    B = np.array(list(tps.BELL_STATES.values()))
    assert B.conj() @ B.T == pytest.approx(np.eye(4))
    for psi in B:
        assert tps.schmidt_number(psi, (2, 2)) == 2
        assert tps.entanglement_entropy(psi, (2, 2)) == pytest.approx(1.0)
        assert tps.concurrence(psi) == pytest.approx(1.0)


def test_product_state_has_no_entanglement():
    psi = tps.product_state(np.array([0.6, 0.8]), np.array([1, 1j]) / np.sqrt(2))
    assert tps.schmidt_number(psi, (2, 2)) == 1
    assert tps.entanglement_entropy(psi, (2, 2)) == pytest.approx(0.0, abs=1e-12)
    assert tps.concurrence(psi) == pytest.approx(0.0, abs=1e-12)


def test_schmidt_decomposition_reconstructs_state():
    rng = np.random.default_rng(1)
    psi = rng.normal(size=6) + 1j * rng.normal(size=6)
    psi /= np.linalg.norm(psi)
    lam, a, b = tps.schmidt_decomposition(psi, (2, 3))
    rebuilt = sum(l * np.kron(ai, bi) for l, ai, bi in zip(lam, a, b))
    assert rebuilt == pytest.approx(psi)
    assert np.sum(lam**2) == pytest.approx(1.0)


L = 1.0
X, DX = interior_grid(0, L, 300)
PSI1 = infinite_well.wavefunction(X, 1, L)
PSI2 = infinite_well.wavefunction(X, 2, L)


def test_exchange_symmetry_and_normalization():
    for kind in ip.KINDS:
        Psi = ip.two_particle_state(PSI1, PSI2, kind)
        assert np.sum(np.abs(Psi) ** 2) * DX**2 == pytest.approx(1.0, rel=1e-6)
    assert ip.is_symmetric(ip.two_particle_state(PSI1, PSI2, "boson"))
    assert ip.is_antisymmetric(ip.two_particle_state(PSI1, PSI2, "fermion"))
    assert np.allclose(ip.two_particle_state(PSI1, PSI1, "fermion"), 0)  # Pauli exclusion


def test_exchange_force_matches_griffiths_formula():
    mean = lambda psi, f: np.sum(f * np.abs(psi) ** 2) * DX  # noqa: E731
    base = mean(PSI1, X**2) + mean(PSI2, X**2) - 2 * mean(PSI1, X) * mean(PSI2, X)
    x_ab = ip.exchange_integral(PSI1, PSI2, X, DX)
    d = ip.mean_square_separation(ip.two_particle_state(PSI1, PSI2, "distinguishable"), X, DX)
    b = ip.mean_square_separation(ip.two_particle_state(PSI1, PSI2, "boson"), X, DX)
    f = ip.mean_square_separation(ip.two_particle_state(PSI1, PSI2, "fermion"), X, DX)
    assert d == pytest.approx(base, rel=1e-8)
    assert b == pytest.approx(base - 2 * abs(x_ab) ** 2, rel=1e-8)
    assert f == pytest.approx(base + 2 * abs(x_ab) ** 2, rel=1e-8)
    assert b < d < f


def test_slater_determinant_antisymmetry():
    orbitals = [lambda x, n=n: np.sqrt(2) * np.sin(n * np.pi * x) for n in (1, 2, 3)]
    a = ip.slater_determinant(orbitals, [0.1, 0.4, 0.7])
    b = ip.slater_determinant(orbitals, [0.4, 0.1, 0.7])
    assert b == pytest.approx(-a)
    assert ip.slater_determinant(orbitals, [0.3, 0.3, 0.8]) == pytest.approx(0, abs=1e-14)
    # two-orbital determinant equals the antisymmetrized product
    two = ip.slater_determinant(orbitals[:2], [0.2, 0.6])
    expected = (
        orbitals[0](0.2) * orbitals[1](0.6) - orbitals[1](0.2) * orbitals[0](0.6)
    ) / np.sqrt(2)
    assert two == pytest.approx(expected)
