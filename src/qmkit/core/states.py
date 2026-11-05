"""
State utilities: normalization, inner products, and expectation values for
discretized (position-space) wavefunctions.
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
