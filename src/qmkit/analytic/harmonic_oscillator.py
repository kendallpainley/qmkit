"""
Quantum harmonic oscillator: energy eigenvalues, Hermite-polynomial eigenfunctions, ladder operator algebra, and coherent states.

Key formulas (see docs/math-reference.md for full derivations):
- E_n = hbar * omega * (n + 1/2)
- psi_n(x) proportional to H_n(sqrt(m*omega/hbar) x) * exp(-m*omega*x^2/2hbar)
- a|n> = sqrt(n)|n-1>,  a_dagger|n> = sqrt(n+1)|n+1>

Matrix representations are given in the truncated number basis
{|0>, ..., |n_max - 1>}; matrix elements near the truncation edge are
therefore inexact (e.g. [a, a_dagger] = 1 fails in the last diagonal entry).
"""
import numpy as np
from scipy.special import gammaln

from qmkit.constants import HBAR


def energy(n: int, omega: float, hbar: float = HBAR) -> float:
    """Energy eigenvalue E_n = hbar omega (n + 1/2) for n = 0, 1, 2, ..."""
    if n < 0:
        raise ValueError("n must be a non-negative integer (n >= 0)")
    return hbar * omega * (n + 0.5)


def characteristic_length(mass: float, omega: float, hbar: float = HBAR) -> float:
    """Oscillator length scale sqrt(hbar / (m omega))."""
    return np.sqrt(hbar / (mass * omega))


def wavefunction(
    x: np.ndarray, n: int, mass: float, omega: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Normalized eigenfunction psi_n(x).

    Evaluated with the stable three-term recurrence for normalized Hermite
    functions rather than H_n directly, so large n does not overflow:
        psi_{k+1} = sqrt(2/(k+1)) xi psi_k - sqrt(k/(k+1)) psi_{k-1}
    """
    if n < 0:
        raise ValueError("n must be a non-negative integer (n >= 0)")
    ell = characteristic_length(mass, omega, hbar)
    xi = np.asarray(x) / ell
    psi_prev = np.zeros_like(xi, dtype=float)
    psi = np.exp(-xi ** 2 / 2) / (np.pi ** 0.25 * np.sqrt(ell))
    for k in range(n):
        psi_prev, psi = psi, np.sqrt(2 / (k + 1)) * xi * psi - np.sqrt(k / (k + 1)) * psi_prev
    return psi


def lowering_operator(n_max: int) -> np.ndarray:
    """Matrix of a in the number basis: a|n> = sqrt(n)|n-1>."""
    return np.diag(np.sqrt(np.arange(1, n_max)), 1)


def raising_operator(n_max: int) -> np.ndarray:
    """Matrix of a_dagger in the number basis: a_dagger|n> = sqrt(n+1)|n+1>."""
    return lowering_operator(n_max).T


def number_operator(n_max: int) -> np.ndarray:
    """Matrix of N = a_dagger a (diagonal 0, 1, ..., n_max - 1)."""
    return np.diag(np.arange(n_max, dtype=float))


def hamiltonian_matrix(n_max: int, omega: float, hbar: float = HBAR) -> np.ndarray:
    """H = hbar omega (N + 1/2) in the number basis."""
    return hbar * omega * (number_operator(n_max) + 0.5 * np.eye(n_max))


def position_matrix(n_max: int, mass: float, omega: float, hbar: float = HBAR) -> np.ndarray:
    """x = sqrt(hbar / 2 m omega) (a + a_dagger) in the number basis."""
    a = lowering_operator(n_max)
    return np.sqrt(hbar / (2 * mass * omega)) * (a + a.T)


def momentum_matrix(n_max: int, mass: float, omega: float, hbar: float = HBAR) -> np.ndarray:
    """p = i sqrt(hbar m omega / 2) (a_dagger - a) in the number basis."""
    a = lowering_operator(n_max)
    return 1j * np.sqrt(hbar * mass * omega / 2) * (a.T - a)


def coherent_state_coefficients(alpha: complex, n_max: int) -> np.ndarray:
    """
    Number-basis amplitudes of the coherent state |alpha>:
        c_n = exp(-|alpha|^2 / 2) alpha^n / sqrt(n!)
    Computed in log space so moderately large |alpha| and n_max are safe.
    """
    n = np.arange(n_max)
    if alpha == 0:
        c = np.zeros(n_max, dtype=complex)
        c[0] = 1.0
        return c
    log_mag = -abs(alpha) ** 2 / 2 + n * np.log(abs(alpha)) - 0.5 * gammaln(n + 1)
    return np.exp(log_mag) * np.exp(1j * n * np.angle(alpha))


def coherent_state(
    x: np.ndarray, t: float, alpha: complex, mass: float, omega: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Closed-form coherent-state wavefunction <x|alpha(t)>, including the
    zero-point phase exp(-i omega t / 2), with alpha(t) = alpha e^(-i omega t):

        psi(x, t) = (1/(pi^(1/4) sqrt(l))) exp(-xi^2/2 + sqrt(2) alpha(t) xi
                    - alpha(t)^2/2 - |alpha|^2/2) e^(-i omega t/2),  xi = x / l

    Equal to sum_n c_n psi_n(x) e^(-i E_n t / hbar) with c_n from
    `coherent_state_coefficients`.
    """
    ell = characteristic_length(mass, omega, hbar)
    xi = np.asarray(x) / ell
    a_t = alpha * np.exp(-1j * omega * t)
    exponent = -xi ** 2 / 2 + np.sqrt(2) * a_t * xi - a_t ** 2 / 2 - abs(alpha) ** 2 / 2
    return np.exp(exponent - 0.5j * omega * t) / (np.pi ** 0.25 * np.sqrt(ell))


def coherent_state_mean_position(
    t: float, alpha: complex, mass: float, omega: float, hbar: float = HBAR
) -> float:
    """<x>(t) = sqrt(2 hbar / m omega) Re[alpha e^(-i omega t)] -- the classical trajectory."""
    return np.sqrt(2 * hbar / (mass * omega)) * np.real(alpha * np.exp(-1j * omega * t))


def coherent_state_mean_momentum(
    t: float, alpha: complex, mass: float, omega: float, hbar: float = HBAR
) -> float:
    """<p>(t) = sqrt(2 hbar m omega) Im[alpha e^(-i omega t)]."""
    return np.sqrt(2 * hbar * mass * omega) * np.imag(alpha * np.exp(-1j * omega * t))
