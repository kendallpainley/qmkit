"""
Partial wave expansion, phase shifts, and total cross section via the optical theorem.

- f(theta) = (1/k) sum_l (2l+1) e^(i delta_l) sin(delta_l) P_l(cos theta)
- sigma = (4 pi / k^2) sum_l (2l+1) sin^2(delta_l) = (4 pi / k) Im f(0)

Phase shifts for an arbitrary short-range central potential are found by
integrating the radial equation u'' = [l(l+1)/r^2 + 2mV/hbar^2 - k^2] u
outward and matching the log-derivative beta = R'/R at r = R to free
spherical Bessel functions:
    tan(delta_l) = [k j_l'(kR) - beta j_l(kR)] / [k y_l'(kR) - beta y_l(kR)]
"""

from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from qmkit.constants import HBAR


def amplitude(theta: np.ndarray, k: float, phase_shifts: np.ndarray) -> np.ndarray:
    """Scattering amplitude f(theta) from phase shifts delta_0, delta_1, ..."""
    cos_t = np.cos(np.asarray(theta))
    return (
        sum(
            (2 * l + 1) * np.exp(1j * d) * np.sin(d) * eval_legendre(l, cos_t)
            for l, d in enumerate(phase_shifts)
        )
        / k
    )


def total_cross_section(k: float, phase_shifts: np.ndarray) -> float:
    """sigma = (4 pi / k^2) sum (2l+1) sin^2 delta_l."""
    l = np.arange(len(phase_shifts))
    return float(4 * np.pi / k**2 * np.sum((2 * l + 1) * np.sin(phase_shifts) ** 2))


def partial_cross_sections(k: float, phase_shifts: np.ndarray) -> np.ndarray:
    """Contribution sigma_l = (4 pi / k^2)(2l+1) sin^2 delta_l of each partial wave."""
    l = np.arange(len(phase_shifts))
    return 4 * np.pi / k**2 * (2 * l + 1) * np.sin(phase_shifts) ** 2


def hard_sphere_phase_shifts(k: float, radius: float, l_max: int) -> np.ndarray:
    """Exact hard-sphere phase shifts, tan(delta_l) = j_l(ka) / y_l(ka)."""
    l = np.arange(l_max + 1)
    ka = k * radius
    return np.arctan(spherical_jn(l, ka) / spherical_yn(l, ka))


def phase_shift(
    potential: Callable[[float], float],
    k: float,
    l: int,
    r_match: float,
    mass: float,
    hbar: float = HBAR,
    r_start: float | None = None,
) -> float:
    """
    Numerical phase shift delta_l (reduced to (-pi/2, pi/2]) for a
    potential that is negligible beyond `r_match`.
    """
    r0 = r_start if r_start is not None else 1e-6 * r_match

    def rhs(r, y):
        u, du = y
        return [du, (l * (l + 1) / r**2 + 2 * mass * potential(r) / hbar**2 - k**2) * u]

    # regular solution u ~ r^(l+1) near the origin
    y0 = [r0 ** (l + 1), (l + 1) * r0**l]
    sol = solve_ivp(
        rhs, (r0, r_match), y0, rtol=1e-10, atol=1e-14 * r0 ** (l + 1), max_step=r_match / 500
    )
    u, du = sol.y[:, -1]
    beta = du / u - 1 / r_match  # R = u / r  =>  R'/R = u'/u - 1/r
    kR = k * r_match
    j, y = spherical_jn(l, kR), spherical_yn(l, kR)
    dj, dy = spherical_jn(l, kR, derivative=True), spherical_yn(l, kR, derivative=True)
    return float(np.arctan((k * dj - beta * j) / (k * dy - beta * y)))


def phase_shifts(
    potential: Callable[[float], float],
    k: float,
    l_max: int,
    r_match: float,
    mass: float,
    hbar: float = HBAR,
) -> np.ndarray:
    """`phase_shift` for l = 0..l_max."""
    return np.array([phase_shift(potential, k, l, r_match, mass, hbar) for l in range(l_max + 1)])
