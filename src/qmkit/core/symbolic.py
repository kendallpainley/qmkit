"""
Sympy-based symbolic commutators, expectation values, and operator identities -- for deriving a result by hand before trusting it numerically.

Operators are plain Python callables acting on sympy expressions in x, e.g.

    >>> from qmkit.core.symbolic import x, hbar, X, P, commutator
    >>> f = sp.Function("f")(x)
    >>> commutator(X, P, f)   # -> I*hbar*f(x)
"""

from collections.abc import Callable

import sympy as sp

x = sp.Symbol("x", real=True)
hbar = sp.Symbol("hbar", positive=True)
m = sp.Symbol("m", positive=True)

Operator = Callable[[sp.Expr], sp.Expr]


def X(f: sp.Expr) -> sp.Expr:
    """Position operator: f -> x f."""
    return x * f


def P(f: sp.Expr) -> sp.Expr:
    """Momentum operator: f -> -i hbar df/dx."""
    return -sp.I * hbar * sp.diff(f, x)


def potential_operator(V: sp.Expr) -> Operator:
    """Multiplication by V(x)."""
    return lambda f: V * f


def hamiltonian(V: sp.Expr, mass: sp.Expr = m) -> Operator:
    """H = -hbar^2/(2m) d^2/dx^2 + V(x)."""
    return lambda f: -(hbar**2) / (2 * mass) * sp.diff(f, x, 2) + V * f


def compose(*ops: Operator) -> Operator:
    """Operator product A B C ... (rightmost acts first)."""

    def product(f):
        for op in reversed(ops):
            f = op(f)
        return f

    return product


def commutator(A: Operator, B: Operator, f: sp.Expr) -> sp.Expr:
    """[A, B] f = A(B f) - B(A f), simplified."""
    return sp.simplify(A(B(f)) - B(A(f)))


def inner_product(phi: sp.Expr, psi: sp.Expr, limits: tuple) -> sp.Expr:
    """<phi|psi> = integral of conj(phi) psi dx over limits = (a, b)."""
    return sp.simplify(sp.integrate(sp.conjugate(phi) * psi, (x, *limits)))


def normalize(psi: sp.Expr, limits: tuple) -> sp.Expr:
    """psi / sqrt(<psi|psi>)."""
    return sp.simplify(psi / sp.sqrt(inner_product(psi, psi, limits)))


def expectation_value(psi: sp.Expr, op: Operator, limits: tuple) -> sp.Expr:
    """<psi|A|psi> / <psi|psi> for an operator callable A."""
    num = sp.integrate(sp.conjugate(psi) * op(psi), (x, *limits))
    return sp.simplify(num / inner_product(psi, psi, limits))


def variational_minimum(
    psi: sp.Expr, V: sp.Expr, parameter: sp.Symbol, limits: tuple, mass: sp.Expr = m
):
    """
    Minimize E(parameter) = <H> over one trial-function parameter.
    Returns (E_min, parameter_value). Picks the stationary point with the
    lowest energy among the real, positive solutions.
    """
    E = expectation_value(psi, hamiltonian(V, mass), limits)
    candidates = [
        s for s in sp.solve(sp.diff(E, parameter), parameter) if s.is_positive is not False
    ]
    best = min(candidates, key=lambda s: sp.N(E.subs(parameter, s).subs({hbar: 1, m: 1})))
    return sp.simplify(E.subs(parameter, best)), best
