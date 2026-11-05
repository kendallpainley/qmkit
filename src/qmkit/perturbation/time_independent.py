"""
First- and second-order energy corrections, first-order wavefunction correction, and degenerate perturbation theory.

Key formulas (see docs/math-reference.md for full derivations):
- E_n^(1) = <n(0)|H'|n(0)>
- E_n^(2) = sum_(m!=n) |<m(0)|H'|n(0)>|^2 / (E_n(0) - E_m(0))

Everything works in the unperturbed eigenbasis: `E0` holds the unperturbed
energies and `V` is the perturbation matrix V_mn = <m(0)|H'|n(0)> in that
basis. `matrix_elements` builds V from grid wavefunctions; analytic bases
(e.g. `harmonic_oscillator.position_matrix`) can be used directly.
Results from a truncated basis are only as good as the truncation.
"""

import numpy as np

DEGENERACY_RTOL = 1e-9


def matrix_elements(states: np.ndarray, perturbation: np.ndarray, dx: float) -> np.ndarray:
    """
    V_mn = integral psi_m*(x) H'(x) psi_n(x) dx for a local perturbation H'(x)
    given on the grid, with `states` of shape (n_states, n_points).
    """
    states = np.asarray(states)
    return (np.conj(states) * perturbation) @ states.T * dx


def _degenerate_with(E0: np.ndarray, n: int, rtol: float) -> np.ndarray:
    scale = max(np.max(np.abs(E0)), 1e-300)
    return np.abs(E0 - E0[n]) <= rtol * scale


def first_order_energies(V: np.ndarray) -> np.ndarray:
    """E_n^(1) = V_nn for every state (non-degenerate theory)."""
    return np.real(np.diag(V))


def second_order_energy(
    E0: np.ndarray, V: np.ndarray, n: int, rtol: float = DEGENERACY_RTOL
) -> float:
    """
    E_n^(2) = sum over m not degenerate with n of |V_mn|^2 / (E_n - E_m).
    Raises if a degenerate partner couples to n (use degenerate theory then).
    """
    E0 = np.asarray(E0, dtype=float)
    degenerate = _degenerate_with(E0, n, rtol)
    couplings = np.abs(V[:, n]) ** 2
    if np.any(
        couplings[degenerate & (np.arange(len(E0)) != n)] > 1e-24 * np.max(couplings, initial=1)
    ):
        raise ValueError(
            f"state {n} is coupled to a degenerate partner; use degenerate_first_order"
        )
    others = ~degenerate
    return float(np.sum(couplings[others] / (E0[n] - E0[others])))


def second_order_energies(
    E0: np.ndarray, V: np.ndarray, rtol: float = DEGENERACY_RTOL
) -> np.ndarray:
    """`second_order_energy` for every state."""
    return np.array([second_order_energy(E0, V, n, rtol) for n in range(len(E0))])


def first_order_state_correction(
    E0: np.ndarray, V: np.ndarray, n: int, rtol: float = DEGENERACY_RTOL
) -> np.ndarray:
    """
    Expansion coefficients of |n^(1)> = sum_{m != n} V_mn / (E_n - E_m) |m^(0)>
    in the unperturbed basis (zero for n itself and its degenerate partners).
    """
    E0 = np.asarray(E0, dtype=float)
    others = ~_degenerate_with(E0, n, rtol)
    c = np.zeros(len(E0), dtype=complex)
    c[others] = V[others, n] / (E0[n] - E0[others])
    return c


def degenerate_first_order(
    E0: np.ndarray, V: np.ndarray, n: int, rtol: float = DEGENERACY_RTOL
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Degenerate perturbation theory for the level containing state n.

    Diagonalizes V within the degenerate subspace. Returns
    (indices, corrections, good_states): the basis indices spanning the
    subspace, the first-order energy shifts (ascending), and the "good"
    zeroth-order states as columns expressed in those indices.
    """
    idx = np.nonzero(_degenerate_with(np.asarray(E0, dtype=float), n, rtol))[0]
    block = V[np.ix_(idx, idx)]
    shifts, vecs = np.linalg.eigh(block)
    return idx, shifts, vecs
