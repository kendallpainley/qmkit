"""
Finite square well transcendental equations for even/odd bound states; numerical root-finding to locate the allowed energies.

Well centered on the origin: V(x) = -V0 for |x| < a (a = width / 2), 0
otherwise. Bound states have -V0 < E < 0. With

    z = a sqrt(2m(E + V0)) / hbar,   z0 = a sqrt(2 m V0) / hbar,

the matching conditions reduce to
    even:  z tan z = sqrt(z0^2 - z^2)
    odd:  -z cot z = sqrt(z0^2 - z^2)
which are solved here in the pole-free forms
    z sin z - sqrt(z0^2 - z^2) cos z = 0   and   z cos z + sqrt(z0^2 - z^2) sin z = 0.
There are 1 + floor(2 z0 / pi) bound states; as V0 -> inf they approach the
infinite-well levels (measured from the bottom).
"""
import numpy as np

from qmkit.constants import HBAR
from qmkit.numerical.utils import find_roots


def z0_parameter(width: float, depth: float, mass: float, hbar: float = HBAR) -> float:
    """Dimensionless well strength z0 = a sqrt(2 m V0) / hbar, a = width / 2."""
    return (width / 2) * np.sqrt(2 * mass * depth) / hbar


def num_bound_states(width: float, depth: float, mass: float, hbar: float = HBAR) -> int:
    """Number of bound states, 1 + floor(2 z0 / pi). Always at least one."""
    return 1 + int(np.floor(2 * z0_parameter(width, depth, mass, hbar) / np.pi))


def _z_roots(z0: float) -> tuple[np.ndarray, np.ndarray]:
    def s(z):
        return np.sqrt(max(z0 ** 2 - z ** 2, 0.0))

    def even(z):
        return z * np.sin(z) - s(z) * np.cos(z)

    def odd(z):
        return z * np.cos(z) + s(z) * np.sin(z)

    n_samples = max(200, int(50 * z0))
    eps = 1e-12 * z0
    return find_roots(even, eps, z0, n_samples), find_roots(odd, eps, z0, n_samples)


def bound_states(
    width: float, depth: float, mass: float, hbar: float = HBAR
) -> tuple[np.ndarray, list[str]]:
    """
    All bound-state energies (ascending, in joules, negative) and their
    parities ("even" / "odd"). The ground state is always even and the
    parities alternate going up.
    """
    z0 = z0_parameter(width, depth, mass, hbar)
    z_even, z_odd = _z_roots(z0)
    a = width / 2
    zs = np.concatenate([z_even, z_odd])
    parities = ["even"] * len(z_even) + ["odd"] * len(z_odd)
    energies = (hbar * zs / a) ** 2 / (2 * mass) - depth
    order = np.argsort(energies)
    return energies[order], [parities[i] for i in order]


def wavefunction(
    x: np.ndarray,
    energy: float,
    parity: str,
    width: float,
    depth: float,
    mass: float,
    hbar: float = HBAR,
) -> np.ndarray:
    """
    Normalized bound-state wavefunction for an energy/parity pair from
    `bound_states`: cos(kx) or sin(kx) inside, matched to exp(-kappa|x|) tails.
    """
    a = width / 2
    k = np.sqrt(2 * mass * (energy + depth)) / hbar
    kappa = np.sqrt(-2 * mass * energy) / hbar
    x = np.asarray(x)
    outside = np.exp(-kappa * (np.abs(x) - a))
    if parity == "even":
        psi = np.where(np.abs(x) < a, np.cos(k * x), np.cos(k * a) * outside)
        norm2 = a + np.sin(2 * k * a) / (2 * k) + np.cos(k * a) ** 2 / kappa
    elif parity == "odd":
        psi = np.where(np.abs(x) < a, np.sin(k * x), np.sign(x) * np.sin(k * a) * outside)
        norm2 = a - np.sin(2 * k * a) / (2 * k) + np.sin(k * a) ** 2 / kappa
    else:
        raise ValueError("parity must be 'even' or 'odd'")
    return psi / np.sqrt(norm2)
