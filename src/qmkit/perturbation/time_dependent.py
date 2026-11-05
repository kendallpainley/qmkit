"""
Interaction picture / Dyson series, first-order transition amplitudes, Fermi's golden rule, and Rabi oscillations.

Key formulas (see docs/math-reference.md for full derivations):
- Gamma = (2*pi/hbar) |<f|H'|i>|^2 rho(E_f)
- c_f^(1)(t) = (-i/hbar) integral_0^t <f|H'(t')|i> e^(i omega_fi t') dt'
- Rabi: P_e(t) = (Omega^2 / Omega_R^2) sin^2(Omega_R t / 2),  Omega_R = sqrt(Omega^2 + Delta^2)
"""
from typing import Callable

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import expm

from qmkit.constants import HBAR


def first_order_amplitude(
    times: np.ndarray, coupling: np.ndarray, omega_fi: float, hbar: float = HBAR
) -> np.ndarray:
    """
    First-order transition amplitude c_f^(1)(t) on a time grid, given the
    matrix element V_fi(t) = <f|H'(t)|i> sampled at `times` (starting at 0)
    and the Bohr frequency omega_fi = (E_f - E_i) / hbar.
    """
    times = np.asarray(times, dtype=float)
    integrand = np.asarray(coupling) * np.exp(1j * omega_fi * times)
    return (-1j / hbar) * cumulative_trapezoid(integrand, times, initial=0)


def constant_perturbation_probability(
    t: np.ndarray, coupling: float, omega_fi: float, hbar: float = HBAR
) -> np.ndarray:
    """
    Closed-form first-order probability for a perturbation switched on at t = 0:
    P(t) = |V_fi|^2 / hbar^2 * sin^2(omega t / 2) / (omega / 2)^2.
    """
    t = np.asarray(t, dtype=float)
    # sin^2(w t / 2) / (w / 2)^2 = t^2 sinc^2(w t / 2 pi); smooth through w = 0, vectorized over t and w
    sinc_term = t ** 2 * np.sinc(np.asarray(omega_fi) * t / (2 * np.pi)) ** 2
    return abs(coupling) ** 2 / hbar ** 2 * sinc_term


def fermi_golden_rule_rate(coupling: float, density_of_states: float, hbar: float = HBAR) -> float:
    """Transition rate Gamma = (2 pi / hbar) |V_fi|^2 rho(E_f) into a continuum."""
    return 2 * np.pi / hbar * abs(coupling) ** 2 * density_of_states


def rabi_frequency_generalized(rabi_frequency: float, detuning: float) -> float:
    """Omega_R = sqrt(Omega^2 + Delta^2)."""
    return float(np.hypot(rabi_frequency, detuning))


def rabi_probability(t: np.ndarray, rabi_frequency: float, detuning: float = 0.0) -> np.ndarray:
    """
    Exact excited-state probability for a two-level system driven in the
    rotating-wave approximation, starting in the ground state.
    """
    omega_r = rabi_frequency_generalized(rabi_frequency, detuning)
    return (rabi_frequency / omega_r) ** 2 * np.sin(omega_r * np.asarray(t) / 2) ** 2


def rabi_hamiltonian(rabi_frequency: float, detuning: float, hbar: float = HBAR) -> np.ndarray:
    """
    Rotating-frame two-level Hamiltonian in the basis (|g>, |e>):
    H = (hbar / 2) [[-Delta, Omega], [Omega, Delta]] with Delta = omega_drive - omega_0.
    `rabi_probability` is its exact solution (only Delta^2 enters).
    """
    return hbar / 2 * np.array([[-detuning, rabi_frequency], [rabi_frequency, detuning]], dtype=complex)


def propagate(
    hamiltonian: Callable[[float], np.ndarray],
    psi0: np.ndarray,
    times: np.ndarray,
    hbar: float = HBAR,
    substeps: int = 10,
) -> np.ndarray:
    """
    Evolve a finite-dimensional state under a time-dependent Hamiltonian
    matrix H(t) using the exponential midpoint rule (unitary, O(dt^2)),
    with `substeps` steps between consecutive output times.
    Returns shape (len(times), len(psi0)).
    """
    times = np.asarray(times, dtype=float)
    psi = np.asarray(psi0, dtype=complex).copy()
    out = [psi.copy()]
    for t0, t1 in zip(times[:-1], times[1:]):
        dt = (t1 - t0) / substeps
        for k in range(substeps):
            t_mid = t0 + (k + 0.5) * dt
            psi = expm(-1j * hamiltonian(t_mid) * dt / hbar) @ psi
        out.append(psi.copy())
    return np.array(out)
