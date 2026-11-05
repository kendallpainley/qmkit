"""
Interaction picture / Dyson series, first-order transition amplitudes, Fermi's golden rule, and Rabi oscillations.

Key formulas (see docs/math-reference.md for full derivations):
- V_I(t) = e^(i H0 t/hbar) V(t) e^(-i H0 t/hbar);  U_I(t) = 1 + sum_k (-i/hbar)^k
  int_0^t dt1 ... int_0^t(k-1) dtk V_I(t1)...V_I(tk)  (Dyson series)
- Gamma = (2*pi/hbar) |<f|H'|i>|^2 rho(E_f)
- c_f^(1)(t) = (-i/hbar) integral_0^t <f|H'(t')|i> e^(i omega_fi t') dt'
- Rabi: P_e(t) = (Omega^2 / Omega_R^2) sin^2(Omega_R t / 2),  Omega_R = sqrt(Omega^2 + Delta^2)
"""

from collections.abc import Callable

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
    sinc_term = t**2 * np.sinc(np.asarray(omega_fi) * t / (2 * np.pi)) ** 2
    return abs(coupling) ** 2 / hbar**2 * sinc_term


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
    return (
        hbar
        / 2
        * np.array([[-detuning, rabi_frequency], [rabi_frequency, detuning]], dtype=complex)
    )


def interaction_picture(
    H0: np.ndarray, perturbation: Callable[[float], np.ndarray], hbar: float = HBAR
) -> Callable[[float], np.ndarray]:
    """
    Return V_I(t) = e^(i H0 t / hbar) V(t) e^(-i H0 t / hbar) as a callable,
    for a time-independent H0 matrix and a perturbation V(t) (callable
    returning a matrix). In the eigenbasis of H0 this is
    (V_I)_mn = V_mn e^(i omega_mn t).
    """
    E, U = np.linalg.eigh(H0)

    def V_I(t: float) -> np.ndarray:
        phase = U @ np.diag(np.exp(1j * E * t / hbar)) @ U.conj().T
        return phase @ perturbation(t) @ phase.conj().T

    return V_I


def dyson_series(
    V_I: Callable[[float], np.ndarray],
    times: np.ndarray,
    order: int,
    hbar: float = HBAR,
    return_terms: bool = False,
) -> np.ndarray:
    """
    Interaction-picture evolution operator U_I(t) from the Dyson series
    truncated at `order`:

        U_I(t) = 1 + sum_{k=1}^{order} U^(k)(t),
        U^(k)(t) = (-i/hbar) int_0^t V_I(t') U^(k-1)(t') dt'

    Each term is built from the previous one by cumulative trapezoidal
    integration on `times` (which must start at 0 and be fine enough to
    resolve V_I). Order 1 reproduces `first_order_amplitude` for the
    matrix element <f|U_I|i>. Returns shape (len(times), d, d), or with
    return_terms=True the individual terms U^(0..order), shape
    (order + 1, len(times), d, d).
    """
    times = np.asarray(times, dtype=float)
    if times[0] != 0:
        raise ValueError("times must start at 0")
    if order < 0:
        raise ValueError("order must be >= 0")
    V = np.array([V_I(t) for t in times])
    d = V.shape[-1]
    term = np.broadcast_to(np.eye(d, dtype=complex), V.shape).copy()
    terms = [term]
    for _ in range(order):
        term = (-1j / hbar) * cumulative_trapezoid(V @ term, times, axis=0, initial=0)
        terms.append(term)
    terms = np.array(terms)
    return terms if return_terms else terms.sum(axis=0)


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
