"""
Bloch sphere visualization of spin-1/2 states from spinor components.

Key formulas (see docs/math-reference.md for full derivations):
- theta = 2*arccos(|c0|),  phi = arg(c1) - arg(c0)

The Bloch vector (sin theta cos phi, sin theta sin phi, cos theta) equals
<sigma> = 2<S>/hbar; for density matrices it is (Tr rho sigma_x, ...),
with length < 1 for mixed states.
"""

import matplotlib.pyplot as plt
import numpy as np

from qmkit.analytic.angular_momentum import PAULI


def bloch_angles(state: np.ndarray) -> tuple[float, float]:
    """(theta, phi) of a spin-1/2 state, normalizing it first; phi in [0, 2 pi)."""
    c0, c1 = np.asarray(state, dtype=complex) / np.linalg.norm(state)
    theta = 2 * np.arccos(np.clip(abs(c0), 0, 1))
    phi = (np.angle(c1) - np.angle(c0)) % (2 * np.pi) if abs(c1) > 1e-15 else 0.0
    return float(theta), float(phi)


def bloch_vector(state: np.ndarray) -> np.ndarray:
    """Bloch vector of a state vector (shape (2,)) or density matrix (shape (2, 2))."""
    state = np.asarray(state, dtype=complex)
    rho = np.outer(state, state.conj()) / np.vdot(state, state).real if state.ndim == 1 else state
    return np.array([np.real(np.trace(rho @ s)) for s in PAULI])


def plot_bloch_sphere(vectors=None, trajectory=None, ax=None, labels: list[str] | None = None):
    """
    Draw the Bloch sphere with optional state arrows (`vectors`, shape
    (n, 3)) and a path (`trajectory`, shape (n_points, 3)), e.g. Larmor
    precession or Rabi flopping. Returns the 3D Axes.
    """
    if ax is None:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(projection="3d")
    u, v = np.mgrid[0 : 2 * np.pi : 40j, 0 : np.pi : 20j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.85", lw=0.5)
    for axis in np.eye(3):
        ax.plot(*np.column_stack([-axis, axis]), color="0.6", lw=0.8)
    for pos, text in [
        ((0, 0, 1.15), r"$|0\rangle$"),
        ((0, 0, -1.25), r"$|1\rangle$"),
        ((1.2, 0, 0), "x"),
        ((0, 1.2, 0), "y"),
    ]:
        ax.text(*pos, text, ha="center")
    if trajectory is not None:
        ax.plot(*np.asarray(trajectory).T, color="C1", lw=1.5)
    if vectors is not None:
        for i, vec in enumerate(np.atleast_2d(vectors)):
            ax.quiver(0, 0, 0, *vec, color=f"C{i % 10}", arrow_length_ratio=0.1, lw=2)
            if labels is not None:
                ax.text(*(1.1 * np.asarray(vec)), labels[i])
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_axis_off()
    return ax
