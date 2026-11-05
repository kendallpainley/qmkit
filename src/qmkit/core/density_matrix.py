"""
Pure vs. mixed states represented as density matrices: partial trace / reduced density matrices, von Neumann entropy.

Key formulas (see docs/math-reference.md for full derivations):
- S = -Tr(rho ln rho)

Composite systems use the np.kron ordering: for subsystem dimensions
dims = (d_A, d_B, ...), basis index = i_A * (d_B * ...) + i_B * (...) + ...
"""

import numpy as np


def pure_state(psi: np.ndarray) -> np.ndarray:
    """rho = |psi><psi| for a (normalized) state vector."""
    psi = np.asarray(psi, dtype=complex)
    return np.outer(psi, psi.conj())


def mixed_state(probabilities: np.ndarray, states: list[np.ndarray]) -> np.ndarray:
    """rho = sum_i p_i |psi_i><psi_i|; probabilities must sum to 1."""
    probabilities = np.asarray(probabilities, dtype=float)
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1):
        raise ValueError("probabilities must be non-negative and sum to 1")
    return sum(p * pure_state(s) for p, s in zip(probabilities, states))


def is_valid(rho: np.ndarray, atol: float = 1e-10) -> bool:
    """True if rho is Hermitian, positive semidefinite, and has unit trace."""
    rho = np.asarray(rho)
    if not np.allclose(rho, rho.conj().T, atol=atol):
        return False
    return bool(
        np.isclose(np.trace(rho).real, 1, atol=atol) and np.linalg.eigvalsh(rho).min() >= -atol
    )


def expectation(rho: np.ndarray, operator: np.ndarray) -> complex:
    """<A> = Tr(rho A)."""
    return complex(np.trace(np.asarray(rho) @ np.asarray(operator)))


def purity(rho: np.ndarray) -> float:
    """Tr(rho^2): 1 for pure states, 1/d for the maximally mixed state."""
    rho = np.asarray(rho)
    return float(np.real(np.trace(rho @ rho)))


def von_neumann_entropy(rho: np.ndarray, base: float = np.e) -> float:
    """S = -Tr(rho log rho) from the eigenvalues of rho (0 log 0 taken as 0)."""
    evals = np.linalg.eigvalsh(np.asarray(rho))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)) / np.log(base))


def partial_trace(rho: np.ndarray, dims: list[int], keep: list[int]) -> np.ndarray:
    """
    Reduced density matrix keeping the subsystems listed in `keep` (indices
    into `dims`) and tracing out the rest.
    """
    dims = list(dims)
    n = len(dims)
    keep = sorted(keep)
    rho_t = np.asarray(rho).reshape(dims + dims)
    # trace out from the highest index down so remaining axis numbers stay valid
    for i in sorted(set(range(n)) - set(keep), reverse=True):
        n_now = rho_t.ndim // 2
        rho_t = np.trace(rho_t, axis1=i, axis2=i + n_now)
    d = int(np.prod([dims[i] for i in keep]))
    return rho_t.reshape(d, d)
