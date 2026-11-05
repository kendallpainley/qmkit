"""
Harmonic potential V(x) = 1/2 * m * omega^2 * x^2, plus an anharmonic (quartic-term) variant useful as a perturbation theory example.
"""
import numpy as np


def harmonic(x: np.ndarray, mass: float, omega: float) -> np.ndarray:
    """V(x) = 1/2 m omega^2 x^2."""
    return 0.5 * mass * omega ** 2 * np.asarray(x) ** 2


def anharmonic(x: np.ndarray, mass: float, omega: float, quartic: float) -> np.ndarray:
    """V(x) = 1/2 m omega^2 x^2 + quartic * x^4."""
    x = np.asarray(x)
    return harmonic(x, mass, omega) + quartic * x ** 4
