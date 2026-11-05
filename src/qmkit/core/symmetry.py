"""
Symmetry operators: parity (x -> -x), spatial translation, and rotation. Used to classify wavefunctions by symmetry and simplify eigenvalue problems.

- Parity: (P psi)(x) = psi(-x), needs a grid symmetric about 0
- Translation: T(a) = exp(-i p a / hbar), (T psi)(x) = psi(x - a), applied
  in momentum space (exact for band-limited states, periodic wrap-around)
- Rotation: R(theta) = exp(-i theta n.J / hbar) for angular momentum matrices
"""

import numpy as np
from scipy.linalg import expm

from qmkit.numerical.utils import grid_spacing, momentum_grid


def _check_symmetric(x: np.ndarray) -> None:
    if not np.allclose(x, -x[::-1], atol=1e-12 * np.max(np.abs(x))):
        raise ValueError("parity needs a grid symmetric about x = 0")


def parity(psi: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(P psi)(x) = psi(-x) on a grid symmetric about 0."""
    _check_symmetric(np.asarray(x))
    return np.asarray(psi)[::-1]


def parity_eigenvalue(psi: np.ndarray, x: np.ndarray, rtol: float = 1e-6) -> int | None:
    """+1 for even states, -1 for odd states, None if psi has no definite parity."""
    psi = np.asarray(psi)
    flipped = parity(psi, x)
    scale = np.max(np.abs(psi))
    if np.max(np.abs(flipped - psi)) <= rtol * scale:
        return 1
    if np.max(np.abs(flipped + psi)) <= rtol * scale:
        return -1
    return None


def translate(psi: np.ndarray, x: np.ndarray, shift: float, hbar: float = 1.0) -> np.ndarray:
    """
    Apply T(a) = exp(-i p a / hbar): returns psi(x - a). The result does not
    depend on hbar (it cancels); the argument only sets the momentum scale.
    """
    grid_spacing(x)
    p = momentum_grid(x, hbar)
    return np.fft.ifft(np.exp(-1j * p * shift / hbar) * np.fft.fft(psi))


def rotation_operator(
    angular_momentum: tuple[np.ndarray, np.ndarray, np.ndarray],
    axis: np.ndarray,
    angle: float,
    hbar: float,
) -> np.ndarray:
    """R = exp(-i angle n.J / hbar) for (Jx, Jy, Jz) matrices and unit axis n."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    nJ = sum(c * J for c, J in zip(axis, angular_momentum))
    return expm(-1j * angle * nJ / hbar)
