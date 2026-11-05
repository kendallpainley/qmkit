"""
Two-particle entangled states, Bell states, and Schmidt decomposition.

Bipartite pure states are vectors in the np.kron(A, B) ordering, i.e.
psi[i * d_B + j] is the amplitude of |i>_A |j>_B.
"""

import numpy as np

_s = 1 / np.sqrt(2)

BELL_STATES = {
    "phi_plus": np.array([_s, 0, 0, _s], dtype=complex),
    "phi_minus": np.array([_s, 0, 0, -_s], dtype=complex),
    "psi_plus": np.array([0, _s, _s, 0], dtype=complex),
    "psi_minus": np.array([0, _s, -_s, 0], dtype=complex),  # the spin singlet
}


def product_state(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a> (x) |b>."""
    return np.kron(a, b)


def schmidt_decomposition(
    psi: np.ndarray, dims: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    |psi> = sum_k lambda_k |a_k>|b_k> via the SVD of the coefficient matrix.

    Returns (coefficients, a_vectors, b_vectors): the Schmidt coefficients
    (non-negative, descending) and the matching orthonormal vectors as rows.
    Only nonzero coefficients are returned.
    """
    M = np.asarray(psi, dtype=complex).reshape(dims)
    U, s, Vh = np.linalg.svd(M, full_matrices=False)
    keep = s > 1e-12 * max(s.max(), 1e-300)
    return s[keep], U[:, keep].T, Vh[keep]


def schmidt_number(psi: np.ndarray, dims: tuple[int, int]) -> int:
    """Number of nonzero Schmidt coefficients: 1 iff the state is a product state."""
    return len(schmidt_decomposition(psi, dims)[0])


def entanglement_entropy(psi: np.ndarray, dims: tuple[int, int], base: float = 2) -> float:
    """
    Von Neumann entropy of either reduced state, -sum lambda^2 log lambda^2
    (in bits by default): 0 for product states, log2(d) when maximally entangled.
    """
    lam2 = schmidt_decomposition(psi, dims)[0] ** 2
    return float(-np.sum(lam2 * np.log(lam2)) / np.log(base))


def concurrence(psi: np.ndarray) -> float:
    """Wootters concurrence of a pure two-qubit state, 2|ad - bc| (0 product, 1 Bell)."""
    a, b, c, d = np.asarray(psi, dtype=complex)
    return float(2 * abs(a * d - b * c))
