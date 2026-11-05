"""
Static plots: |psi(x)|^2, energy level diagrams, and radial probability densities.

Every function draws onto `ax` if given (otherwise a new figure) and returns
the Axes, so plots compose and can be restyled by the caller.
"""

import matplotlib.pyplot as plt
import numpy as np

from qmkit.analytic import hydrogen_atom
from qmkit.constants import BOHR_RADIUS


def _axes(ax):
    return ax if ax is not None else plt.subplots()[1]


def plot_wavefunction(
    x: np.ndarray, psi: np.ndarray, ax=None, label: str | None = None, show_phase: bool = False
):
    """
    Plot a wavefunction. Real states are drawn directly; complex states show
    |psi|^2 (and, with show_phase=True, Re/Im parts as thin lines).
    """
    ax = _axes(ax)
    psi = np.asarray(psi)
    if np.iscomplexobj(psi) and np.any(np.imag(psi) != 0):
        ax.plot(x, np.abs(psi) ** 2, label=label or r"$|\psi|^2$")
        if show_phase:
            ax.plot(x, psi.real, lw=0.8, alpha=0.7, label=r"Re $\psi$")
            ax.plot(x, psi.imag, lw=0.8, alpha=0.7, label=r"Im $\psi$")
    else:
        ax.plot(x, np.real(psi), label=label or r"$\psi$")
    ax.set_xlabel("x")
    if label or show_phase:
        ax.legend()
    return ax


def plot_probability_density(
    x: np.ndarray, psi: np.ndarray, ax=None, fill: bool = True, label: str | None = None
):
    """Plot |psi(x)|^2, optionally shaded."""
    ax = _axes(ax)
    rho = np.abs(np.asarray(psi)) ** 2
    (line,) = ax.plot(x, rho, label=label)
    if fill:
        ax.fill_between(x, rho, alpha=0.25, color=line.get_color())
    ax.set_xlabel("x")
    ax.set_ylabel(r"$|\psi(x)|^2$")
    return ax


def energy_level_diagram(
    energies: np.ndarray, labels: list[str] | None = None, ax=None, unit: str = ""
):
    """Horizontal-line level diagram, with an optional text label beside each level."""
    ax = _axes(ax)
    energies = np.asarray(energies, dtype=float)
    for i, E in enumerate(energies):
        ax.hlines(E, 0, 1, colors="C0")
        if labels is not None:
            ax.text(1.03, E, labels[i], va="center")
    ax.set_xlim(-0.1, 1.4)
    ax.set_xticks([])
    ax.set_ylabel(f"Energy{f' ({unit})' if unit else ''}")
    return ax


def plot_states_in_potential(
    x: np.ndarray,
    V: np.ndarray,
    energies: np.ndarray,
    states: np.ndarray,
    ax=None,
    scale: float | None = None,
    density: bool = False,
):
    """
    Classic textbook figure: the potential, each level as a dashed line, and
    each eigenfunction (or |psi|^2) drawn offset at its energy. `scale` sets
    the wavefunction height in energy units (default: 40% of the mean level spacing).
    """
    ax = _axes(ax)
    energies = np.asarray(energies)
    ax.plot(x, V, color="k", lw=1.5)
    if scale is None:
        spacing = np.mean(np.diff(energies)) if len(energies) > 1 else (np.max(V) - np.min(V)) / 4
        scale = 0.4 * spacing
    for E, psi in zip(energies, states):
        curve = np.abs(psi) ** 2 if density else np.real(psi)
        curve = curve / np.max(np.abs(curve)) * scale
        ax.axhline(E, color="0.6", ls="--", lw=0.8)
        ax.plot(x, E + curve)
    pad = 0.5 * scale + 0.1 * (energies.max() - energies.min() + 1e-300)
    ax.set_ylim(min(np.min(V), energies.min() - pad), energies.max() + 2 * pad)
    ax.set_xlabel("x")
    ax.set_ylabel("Energy")
    return ax


def plot_radial_density(
    n_l_pairs: list[tuple[int, int]], r_max_bohr: float = 30.0, ax=None, Z: int = 1
):
    """Hydrogen radial densities r^2 |R_nl|^2 versus r in units of a0."""
    ax = _axes(ax)
    r = np.linspace(0, r_max_bohr, 2000)
    for n, l in n_l_pairs:
        P = hydrogen_atom.radial_probability_density(r * BOHR_RADIUS, n, l, Z) * BOHR_RADIUS
        ax.plot(r, P, label=f"n={n}, l={l}")
    ax.set_xlabel(r"$r / a_0$")
    ax.set_ylabel(r"$r^2 |R_{nl}|^2$  (per $a_0$)")
    ax.legend()
    return ax
