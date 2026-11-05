# qmkit

A Python toolkit for computing and modeling solutions to quantum mechanics
problems -- closed-form (analytic) results, numerical solvers, perturbation
theory, scattering theory, and visualization, backed by a tested package and
explored through Jupyter notebooks.

See `docs/repository-design.md` for the full design rationale and
`docs/math-reference.md` for the equations each module implements.

## Project layout

- `src/qmkit/` -- the installable package: analytic solutions, numerical
  solvers, perturbation theory, scattering, semiclassical methods, many-body,
  and visualization modules.
- `notebooks/` -- exploration and modeling notebooks, one per topic, built on
  top of `qmkit`.
- `tests/` -- pytest suite; analytic results are checked against known
  textbook values, numerical solvers are checked for convergence to the
  matching analytic case.
- `docs/` -- design docs (structure rationale + math reference).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev,notebooks]"
```

## Running tests

```bash
pytest
```

Tests and dev tools are for working on qmkit itself. They are not part of the
installed package, so a plain `pip install qmkit` doesn't include them.

## Linting and formatting

[ruff](https://docs.astral.sh/ruff/) handles both. Run these before committing:

```bash
ruff format .   # rewrite code into a consistent style (spacing, quotes, line breaks)
ruff check .    # flag likely bugs: unused/undefined names, bad imports, etc.
```

`ruff check --fix .` fixes what it safely can. CI runs both checks on every push.

## Running notebooks

```bash
jupyter lab
```

## What's in it

| Area | Highlights |
| --- | --- |
| `analytic` | infinite well (1D/3D, degeneracies, exact ⟨x⟩/⟨p⟩ in superpositions, revivals), harmonic oscillator (ladder algebra, coherent states), finite well, delta potential, step/barrier tunneling, hydrogen-like atoms, angular momentum + Clebsch-Gordan, rigid rotor spectra |
| `numerical` | finite-difference and Numerov shooting eigensolvers, sinc-DVR and oscillator-basis spectral methods, Crank-Nicolson and split-step Fourier propagation (with automatic norm checks), variational / Rayleigh-Ritz |
| `perturbation` | non-degenerate and degenerate time-independent theory, interaction picture and Dyson series, first-order transition amplitudes, Fermi's golden rule, Rabi oscillations |
| `scattering` | Born approximation (Yukawa, Rutherford), partial waves with numerical phase shifts, optical theorem, Breit-Wigner resonances |
| `semiclassical` | WKB quantization, wavefunctions with connection formulas, and tunneling; Bohr-Sommerfeld |
| `many_body` | (anti)symmetrized states, exchange force, Slater determinants, Bell states, Schmidt decomposition, entanglement measures |
| `core` | operators, commutator identities, generic ladder operators, uncertainty, probability current, Ehrenfest and continuity checks, density matrices / partial trace, position-momentum FFT, symmetry operators, sympy derivation helpers |
| `potentials` | harmonic/anharmonic, Coulomb/Yukawa, Morse, Kronig-Penney, square wells, custom builders |
| `visualization` | level diagrams, states-in-potential plots, radial densities, wavepacket and Rabi animations, Bloch sphere |

Functions take SI units by default. Functions that depend on hbar accept an
`hbar=` keyword, so natural units (hbar = m = 1) work by passing `hbar=1.0`.
The exception is `hydrogen_atom`, whose energies are in joules; its
wavefunctions take a `bohr_radius=` keyword instead.

## Quick example

```python
from qmkit.numerical import finite_difference
from qmkit.numerical.utils import interior_grid

x, _ = interior_grid(-10, 10, 2000)
energies, states = finite_difference.solve(x, 0.5 * x**2, mass=1.0, n_states=4, hbar=1.0)
print(energies)  # ~[0.5, 1.5, 2.5, 3.5]
```

## Status

All modules in the design doc are implemented. The test suite checks
analytic formulas against textbook values and checks every numerical method
for convergence to the matching analytic result. Each notebook in
`notebooks/` walks through one topic.

Out of scope for now (possible future extensions): open quantum systems,
second quantization, relativistic corrections.
