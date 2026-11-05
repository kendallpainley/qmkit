"""
State utilities: normalization, inner products, and expectation values for
discretized (position-space) wavefunctions, plus physics checks on time
evolution: Ehrenfest's theorem and the continuity equation.
"""

import numpy as np
from scipy.integrate import trapezoid


def normalize(psi: np.ndarray, dx: float) -> np.ndarray:
    """Rescale `psi` so that the trapezoidal-rule norm integral |psi|^2 dx = 1."""
    norm = np.sqrt(trapezoid(np.abs(psi) ** 2, dx=dx))
    if norm == 0:
        raise ValueError("Cannot normalize a zero wavefunction.")
    return psi / norm


def inner_product(phi: np.ndarray, psi: np.ndarray, dx: float) -> complex:
    """Return <phi|psi> = integral of phi* psi dx (trapezoidal rule)."""
    return trapezoid(np.conj(phi) * psi, dx=dx)


def expectation_value(psi: np.ndarray, operator: np.ndarray, dx: float) -> complex:
    """
    Return <psi|A|psi> for an operator represented as a matrix acting on the
    discretized wavefunction `psi`.
    """
    return inner_product(psi, operator @ psi, dx=dx)


def probability_density(psi: np.ndarray) -> np.ndarray:
    """Return |psi(x)|^2."""
    return np.abs(psi) ** 2


def probability_current(psi: np.ndarray, dx: float, mass: float, hbar: float) -> np.ndarray:
    """
    Probability current J = (hbar / m) Im(psi* dpsi/dx), equivalent to
    (hbar / 2mi)(psi* psi' - psi psi*'). Derivative by central differences.
    """
    dpsi = np.gradient(psi, dx)
    return (hbar / mass) * np.imag(np.conj(psi) * dpsi)


def ehrenfest_rate(
    psi: np.ndarray,
    hamiltonian: np.ndarray,
    operator: np.ndarray,
    dx: float,
    hbar: float,
    operator_time_derivative: np.ndarray | None = None,
) -> float:
    """
    Ehrenfest's theorem: the rate of change of <A> predicted from the state
    at one instant,

        d<A>/dt = (i / hbar) <[H, A]> + <dA/dt>.

    Compare against a finite difference of <A>(t) from a propagator as a
    physics-level sanity check (e.g. d<x>/dt = <p>/m, d<p>/dt = -<dV/dx>).
    `operator_time_derivative` is dA/dt for explicitly time-dependent A.
    """
    HA = hamiltonian @ operator - operator @ hamiltonian
    rate = (1j / hbar) * expectation_value(psi, HA, dx)
    if operator_time_derivative is not None:
        rate += expectation_value(psi, operator_time_derivative, dx)
    return float(np.real(rate))


def continuity_residual(
    psi_t: np.ndarray, times: np.ndarray, dx: float, mass: float, hbar: float
) -> np.ndarray:
    """
    Residual of the continuity equation, d|psi|^2/dt + dJ/dx, for a sampled
    evolution `psi_t` of shape (len(times), n_points). Uses central
    differences in t and x, so it is evaluated at the interior times
    times[1:-1] and is zero up to O(dt^2, dx^2) for a correct solution.
    Returns shape (len(times) - 2, n_points).
    """
    psi_t = np.asarray(psi_t)
    times = np.asarray(times, dtype=float)
    rho = np.abs(psi_t) ** 2
    drho_dt = (rho[2:] - rho[:-2]) / (times[2:] - times[:-2])[:, None]
    J = np.array([probability_current(psi, dx, mass, hbar) for psi in psi_t[1:-1]])
    dJ_dx = np.gradient(J, dx, axis=1)
    return drho_dt + dJ_dx
