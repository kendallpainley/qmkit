"""
Matplotlib animations of time-dependent states: wavepacket spreading, tunneling, Rabi flopping.

Each function returns a `matplotlib.animation.FuncAnimation`. In a notebook,
display with `IPython.display.HTML(anim.to_jshtml())`; to save, use
`anim.save("out.gif", writer="pillow")`.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def animate_wavepacket(
    x: np.ndarray,
    times: np.ndarray,
    psi_t: np.ndarray,
    V: np.ndarray | None = None,
    interval: int = 40,
    show_parts: bool = False,
):
    """
    Animate |psi(x, t)|^2 from propagator output (`times`, `psi_t` as
    returned by `numerical.time_evolution`). If `V` is given it is drawn
    rescaled to the density axis (useful for tunneling through barriers).
    """
    psi_t = np.asarray(psi_t)
    rho = np.abs(psi_t) ** 2
    top = 1.1 * rho.max()
    fig, ax = plt.subplots()
    if V is not None:
        V = np.asarray(V, dtype=float)
        span = np.ptp(V) or 1.0
        ax.fill_between(x, (V - V.min()) / span * 0.8 * top, color="0.85", label="V(x) (scaled)")
    (line,) = ax.plot(x, rho[0], lw=2, label=r"$|\psi|^2$")
    if show_parts:
        (re_line,) = ax.plot(x, psi_t[0].real, lw=0.8, alpha=0.6, label=r"Re $\psi$")
        (im_line,) = ax.plot(x, psi_t[0].imag, lw=0.8, alpha=0.6, label=r"Im $\psi$")
        bound = np.abs(psi_t).max() * 1.1
        ax.set_ylim(-bound, max(bound, top))
    else:
        ax.set_ylim(0, top)
    title = ax.set_title(f"t = {times[0]:.3g}")
    ax.set_xlabel("x")
    ax.legend(loc="upper right")

    def update(i):
        line.set_ydata(rho[i])
        artists = [line, title]
        if show_parts:
            re_line.set_ydata(psi_t[i].real)
            im_line.set_ydata(psi_t[i].imag)
            artists += [re_line, im_line]
        title.set_text(f"t = {times[i]:.3g}")
        return artists

    anim = FuncAnimation(fig, update, frames=len(times), interval=interval, blit=False)
    plt.close(fig)
    return anim


def animate_rabi(times: np.ndarray, excited_probability: np.ndarray, interval: int = 40):
    """Animate the excited-state population of a two-level system as a growing trace with a population bar."""
    times = np.asarray(times)
    P = np.asarray(excited_probability)
    fig, (ax_t, ax_bar) = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw={"width_ratios": [4, 1]})
    (trace,) = ax_t.plot([], [], lw=2)
    ax_t.set_xlim(times[0], times[-1])
    ax_t.set_ylim(0, 1.05)
    ax_t.set_xlabel("t")
    ax_t.set_ylabel(r"$P_e(t)$")
    bars = ax_bar.bar(["g", "e"], [1 - P[0], P[0]], color=["C0", "C3"])
    ax_bar.set_ylim(0, 1)

    def update(i):
        trace.set_data(times[: i + 1], P[: i + 1])
        bars[0].set_height(1 - P[i])
        bars[1].set_height(P[i])
        return [trace, *bars]

    anim = FuncAnimation(fig, update, frames=len(times), interval=interval, blit=False)
    plt.close(fig)
    return anim
