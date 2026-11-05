"""
Time propagation of the time-dependent Schrodinger equation via Crank-Nicolson and split-step Fourier methods, with norm-conservation checks.

Key formulas (see docs/math-reference.md for full derivations):
- i*hbar dPsi/dt = H Psi

- Crank-Nicolson: (1 + i H dt / 2 hbar) Psi^(n+1) = (1 - i H dt / 2 hbar) Psi^n.
  Unitary and unconditionally stable; uses the finite-difference H, so psi
  vanishes just outside the grid (hard walls).
- Split-step Fourier (Strang splitting):
  Psi -> e^(-iV dt/2hbar) F^-1 e^(-i p^2 dt/2m hbar) F e^(-iV dt/2hbar) Psi.
  Spectrally accurate in space, O(dt^2) in time; boundaries are periodic,
  so keep the grid wide enough that the packet never reaches the edges.

Both propagators return (times, psi_t) with psi_t of shape (n_saved, len(x)),
and check norm conservation automatically (a RuntimeWarning on drift).
"""

import warnings

import numpy as np
from scipy.linalg import solve_banded

from qmkit.constants import HBAR
from qmkit.numerical.finite_difference import hamiltonian_diagonals
from qmkit.numerical.utils import grid_spacing, momentum_grid


def gaussian_wavepacket(
    x: np.ndarray, x0: float, sigma: float, p0: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Normalized Gaussian packet centered at x0 with position spread sigma
    (so Delta x = sigma) and mean momentum p0.
    """
    x = np.asarray(x)
    return (2 * np.pi * sigma**2) ** -0.25 * np.exp(
        -((x - x0) ** 2) / (4 * sigma**2) + 1j * p0 * x / hbar
    )


def free_gaussian_width(t: float, sigma: float, mass: float, hbar: float = HBAR) -> float:
    """Analytic spread of a free Gaussian packet: sigma(t) = sigma sqrt(1 + (hbar t / 2 m sigma^2)^2)."""
    return sigma * np.sqrt(1 + (hbar * t / (2 * mass * sigma**2)) ** 2)


def norm(psi: np.ndarray, dx: float) -> float:
    """Integral of |psi|^2 dx (rectangle rule, consistent with the grid solvers)."""
    return float(np.sum(np.abs(psi) ** 2) * dx)


def _save_indices(n_steps: int, save_every: int) -> set[int]:
    return set(range(0, n_steps + 1, save_every)) | {n_steps}


def _check_norm(method: str, psi0: np.ndarray, psi: np.ndarray, tol: float | None) -> None:
    # Both propagators are unitary, so any norm drift beyond round-off means
    # something is wrong (a complex V, NaNs from a too-large dt, etc.).
    if tol is None:
        return
    n0, n1 = np.vdot(psi0, psi0).real, np.vdot(psi, psi).real
    drift = abs(n1 - n0) / n0 if n0 else abs(n1)
    if not drift <= tol:  # also catches NaN
        warnings.warn(
            f"{method}: norm changed by a relative {drift:.2e} (tolerance {tol:.0e}); "
            "check V is real and dt is small enough, or pass norm_tolerance=None",
            RuntimeWarning,
            stacklevel=3,
        )


def crank_nicolson(
    psi0: np.ndarray,
    x: np.ndarray,
    V: np.ndarray,
    mass: float,
    dt: float,
    n_steps: int,
    hbar: float = HBAR,
    save_every: int = 1,
    norm_tolerance: float | None = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Propagate `psi0` for `n_steps` steps of size `dt` with Crank-Nicolson.
    Warns if the norm drifts by more than `norm_tolerance` (None disables).
    """
    diag, off = hamiltonian_diagonals(x, V, mass, hbar)
    c = 1j * dt / (2 * hbar)
    # banded form of A = 1 + c H for solve_banded((1, 1), ...)
    ab = np.zeros((3, len(x)), dtype=complex)
    ab[0, 1:] = c * off
    ab[1] = 1 + c * diag
    ab[2, :-1] = c * off

    psi = np.asarray(psi0, dtype=complex).copy()
    keep = _save_indices(n_steps, save_every)
    times, saved = [0.0], [psi.copy()]
    for step in range(1, n_steps + 1):
        rhs = (1 - c * diag) * psi
        rhs[:-1] -= c * off * psi[1:]
        rhs[1:] -= c * off * psi[:-1]
        psi = solve_banded((1, 1), ab, rhs)
        if step in keep:
            times.append(step * dt)
            saved.append(psi.copy())
    _check_norm("crank_nicolson", saved[0], psi, norm_tolerance)
    return np.array(times), np.array(saved)


def split_step(
    psi0: np.ndarray,
    x: np.ndarray,
    V: np.ndarray,
    mass: float,
    dt: float,
    n_steps: int,
    hbar: float = HBAR,
    save_every: int = 1,
    norm_tolerance: float | None = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Propagate `psi0` with the split-step Fourier method (periodic boundaries).
    Warns if the norm drifts by more than `norm_tolerance` (None disables).
    """
    grid_spacing(x)  # validates uniformity
    p = momentum_grid(x, hbar)
    half_potential = np.exp(-1j * np.asarray(V) * dt / (2 * hbar))
    kinetic = np.exp(-1j * p**2 * dt / (2 * mass * hbar))

    psi = np.asarray(psi0, dtype=complex).copy()
    keep = _save_indices(n_steps, save_every)
    times, saved = [0.0], [psi.copy()]
    for step in range(1, n_steps + 1):
        psi = half_potential * np.fft.ifft(kinetic * np.fft.fft(half_potential * psi))
        if step in keep:
            times.append(step * dt)
            saved.append(psi.copy())
    _check_norm("split_step", saved[0], psi, norm_tolerance)
    return np.array(times), np.array(saved)


def evolve_in_eigenbasis(
    psi0: np.ndarray,
    energies: np.ndarray,
    states: np.ndarray,
    dx: float,
    times: np.ndarray,
    hbar: float = HBAR,
) -> np.ndarray:
    """
    Exact evolution within a set of (orthonormal, grid-normalized) eigenstates,
    e.g. from `finite_difference.solve`: Psi(t) = sum_n c_n e^(-i E_n t / hbar) psi_n
    with c_n = <psi_n|psi0>. Components outside the supplied states are dropped.
    Returns shape (len(times), len(psi0)).
    """
    coeffs = np.conj(states) @ np.asarray(psi0) * dx
    phases = np.exp(-1j * np.outer(times, energies) / hbar)
    return (phases * coeffs) @ states
