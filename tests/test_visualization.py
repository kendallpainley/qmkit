"""Smoke tests for qmkit.visualization plus numeric checks of the Bloch-sphere math."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from qmkit.analytic import angular_momentum as am  # noqa: E402
from qmkit.analytic import harmonic_oscillator as ho  # noqa: E402
from qmkit.visualization import animations, bloch_sphere, plots  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_bloch_angles_and_vector_roundtrip():
    theta, phi = 1.2, 4.0
    state = np.exp(0.3j) * am.spinor(theta, phi)  # global phase must not matter
    assert bloch_sphere.bloch_angles(state) == pytest.approx((theta, phi))
    expected = [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    assert bloch_sphere.bloch_vector(state) == pytest.approx(expected)


def test_bloch_vector_of_mixed_state_is_shorter():
    rho = 0.7 * np.outer(am.SPIN_UP, am.SPIN_UP) + 0.3 * np.outer(am.SPIN_DOWN, am.SPIN_DOWN)
    assert bloch_sphere.bloch_vector(rho) == pytest.approx([0, 0, 0.4])


def test_static_plots_render():
    x = np.linspace(-5, 5, 200)
    psi = ho.wavefunction(x, 1, 1.0, 1.0, 1.0)
    plots.plot_wavefunction(x, psi)
    plots.plot_wavefunction(x, psi * np.exp(1j * x), show_phase=True)
    plots.plot_probability_density(x, psi)
    plots.energy_level_diagram([0.5, 1.5, 2.5], labels=["0", "1", "2"], unit="hbar omega")
    states = np.array([ho.wavefunction(x, n, 1.0, 1.0, 1.0) for n in range(3)])
    plots.plot_states_in_potential(x, 0.5 * x**2, np.arange(3) + 0.5, states)
    plots.plot_radial_density([(1, 0), (2, 1)])
    bloch_sphere.plot_bloch_sphere(
        vectors=[[0, 0, 1]], trajectory=np.array([[1, 0, 0], [0, 1, 0]]), labels=["up"]
    )


@pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")
def test_animations_build_and_step():
    x = np.linspace(-5, 5, 100)
    times = np.linspace(0, 1, 5)
    psi_t = np.array([np.exp(-((x - t) ** 2)) * (1 + 0j) for t in times])
    anim = animations.animate_wavepacket(x, times, psi_t, V=0.1 * x**2, show_parts=True)
    anim._func(3)
    rabi = animations.animate_rabi(times, np.sin(times) ** 2)
    rabi._func(2)
