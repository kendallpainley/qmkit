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

## Running notebooks

```bash
jupyter lab
```

## Status

Actively under construction. `qmkit.analytic.infinite_well` is the first
fully worked module (formulas + tests + notebook) -- everything else in
`src/qmkit/` is scaffolded with docstrings describing what it will implement
next.
