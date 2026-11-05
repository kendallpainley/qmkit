"""
Position <-> momentum representation via FFT-based basis change, plus helpers for building consistent position/momentum grids together.

    phi(p) = (1 / sqrt(2 pi hbar)) integral psi(x) e^(-i p x / hbar) dx

On a uniform grid x_j = x_0 + j dx this is dx / sqrt(2 pi hbar) times
e^(-i p x_0 / hbar) times the DFT, evaluated on p_k = 2 pi hbar k / (N dx).
The momentum grid returned here is sorted (fftshifted) so it can be
plotted directly, and both directions preserve the continuum norm.
Resolve the state on the grid (dx small enough that |phi(p)| is negligible
at |p| = pi hbar / dx) to avoid aliasing.
"""

import numpy as np

from qmkit.numerical.utils import grid_spacing


def momentum_grid_for(x: np.ndarray, hbar: float) -> np.ndarray:
    """Sorted momentum grid conjugate to the uniform position grid `x`."""
    dx = grid_spacing(x)
    return np.fft.fftshift(2 * np.pi * hbar * np.fft.fftfreq(len(x), d=dx))


def position_to_momentum(
    psi: np.ndarray, x: np.ndarray, hbar: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (p, phi) with phi the momentum-space wavefunction on the sorted grid p."""
    dx = grid_spacing(x)
    p = momentum_grid_for(x, hbar)
    phi = np.fft.fftshift(np.fft.fft(psi)) * dx / np.sqrt(2 * np.pi * hbar)
    return p, phi * np.exp(-1j * p * x[0] / hbar)


def momentum_to_position(phi: np.ndarray, p: np.ndarray, x: np.ndarray, hbar: float) -> np.ndarray:
    """Inverse of `position_to_momentum`: recover psi on grid `x` from phi on its sorted grid `p`."""
    dx = grid_spacing(x)
    shifted = np.fft.ifftshift(phi * np.exp(1j * p * x[0] / hbar))
    return np.fft.ifft(shifted) * np.sqrt(2 * np.pi * hbar) / dx
