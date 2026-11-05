# QM Project — Repository Design

Status: **approved design, not yet scaffolded**. Scope: undergrad + grad topics, non-relativistic, closed-system QM (no open-systems/decoherence, second quantization, or relativistic corrections — revisit later if wanted). Package name: **`qmkit`**.

## Philosophy

Split the project into an installable Python package (the "engine" — reusable, tested formulas and solvers) and a notebooks folder (exploration, modeling, visualization) that imports from it. Anything used in more than one notebook graduates into the package. This keeps notebooks readable as "set up problem → call qmkit → plot/interpret" instead of accumulating duplicated logic.

Symbolic math (sympy) sits alongside numeric (numpy/scipy) — a lot of QM work starts as a derivation (commutators, expectation values, perturbation series) before numbers get plugged in.

## Directory layout

```
qm-project/
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── src/
│   └── qmkit/
│       ├── __init__.py
│       ├── constants.py              # ħ, m_e, e, a_0, etc. via scipy.constants
│       ├── config.py                 # unit system, default grid/tolerance settings
│       ├── core/
│       │   ├── operators.py          # position/momentum ops, commutators, ladder ops
│       │   ├── states.py             # normalization, expectation values, inner products
│       │   ├── basis.py              # position/momentum representations, FFT-based basis change
│       │   ├── symmetry.py           # parity, translation, rotation operators
│       │   ├── density_matrix.py     # pure vs mixed states, reduced density matrices, von Neumann entropy
│       │   └── symbolic.py           # sympy helpers for deriving formulas by hand
│       ├── potentials/               # reusable library of potential functions, shared across analytic + numerical
│       │   ├── square_well.py
│       │   ├── harmonic.py
│       │   ├── coulomb.py
│       │   ├── morse.py              # molecular vibration potential
│       │   ├── periodic.py           # Kronig–Penney model
│       │   └── custom.py             # user-defined potential builder
│       ├── analytic/                 # closed-form solutions
│       │   ├── infinite_well.py
│       │   ├── infinite_well_3d.py   # 3D box, degeneracy
│       │   ├── harmonic_oscillator.py
│       │   ├── finite_well.py
│       │   ├── tunneling.py          # barriers, transmission/reflection coefficients
│       │   ├── delta_potential.py    # bound + scattering states for delta well/barrier
│       │   ├── hydrogen_atom.py      # radial functions, spherical harmonics
│       │   ├── angular_momentum.py   # spin, Pauli matrices, addition of angular momentum
│       │   └── rigid_rotor.py        # diatomic rotor, rotational spectra
│       ├── semiclassical/            # approximation methods that bridge classical and quantum
│       │   ├── wkb.py
│       │   └── bohr_sommerfeld.py
│       ├── numerical/                # solvers for problems with no closed form
│       │   ├── finite_difference.py  # discretize H, diagonalize
│       │   ├── shooting_method.py
│       │   ├── time_evolution.py     # Crank–Nicolson / split-step Fourier
│       │   ├── variational.py
│       │   ├── spectral_methods.py   # basis-set diagonalization (DVR, harmonic-oscillator basis)
│       │   └── utils.py              # shared grid setup, root-finders, eigensolver wrappers
│       ├── perturbation/
│       │   ├── time_independent.py   # non-degenerate + degenerate
│       │   └── time_dependent.py     # incl. Fermi's golden rule
│       ├── scattering/
│       │   ├── born_approximation.py
│       │   ├── partial_waves.py
│       │   └── resonances.py         # Breit–Wigner resonances, phase-shift analysis
│       ├── many_body/
│       │   ├── identical_particles.py    # symmetrization, Slater determinants
│       │   └── two_particle_systems.py   # entanglement, Bell states, Schmidt decomposition
│       └── visualization/
│           ├── plots.py              # |ψ|², energy level diagrams, radial densities
│           ├── animations.py         # wavepacket evolution, tunneling, Rabi flopping
│           └── bloch_sphere.py       # dedicated spin-state visualization
├── notebooks/
│   ├── 01_infinite_square_well.ipynb
│   ├── 02_harmonic_oscillator.ipynb
│   ├── 03_finite_well_and_tunneling.ipynb
│   ├── 04_hydrogen_atom.ipynb
│   ├── 05_spin_and_angular_momentum.ipynb
│   ├── 06_wavepacket_time_evolution.ipynb
│   ├── 07_perturbation_theory.ipynb
│   ├── 08_variational_method.ipynb
│   ├── 09_scattering.ipynb
│   ├── 10_identical_particles.ipynb
│   ├── 11_wkb_and_semiclassical.ipynb
│   └── 12_rigid_rotor_and_molecular_potentials.ipynb
├── tests/
│   ├── test_analytic.py              # check against known textbook results
│   ├── test_numerical.py             # check solvers converge to analytic cases
│   └── test_perturbation.py
├── docs/                             # this design doc + math-reference.md
└── .github/
    └── workflows/
        └── tests.yml                 # run pytest on push/PR
```

## Key decisions

- **`src/` layout + `pyproject.toml`**: enables `pip install -e .`, so both notebooks and tests import `qmkit` cleanly without `sys.path` hacks.
- **`potentials/` as a shared library**: potential functions (square well, harmonic, Coulomb, Morse, periodic, custom) are defined once and consumed by both `analytic/` (closed-form solutions for that potential) and `numerical/` (generic solvers that take any potential function) — avoids redefining the same potential in five places.
- **`analytic/` vs `numerical/` split**: numerical solvers (finite-difference Hamiltonian, shooting method, spectral methods) get validated in tests against analytic cases that have known closed-form answers (infinite well, harmonic oscillator).
- **`semiclassical/` as its own category**: WKB and Bohr–Sommerfeld sit conceptually between `analytic/` (exact) and `numerical/` (fully discretized) — approximation methods derived by hand, not solved on a grid.
- **`core/basis.py` and `core/density_matrix.py`**: give the package a real representation-independent foundation — switching between position/momentum space, and handling mixed states — rather than every module assuming position-space wavefunctions on an implicit grid.
- **Core libraries**: numpy, scipy (linear algebra, constants, integration), matplotlib (static plots + animations), sympy (symbolic derivations). Consider `ipywidgets` for interactive parameter sliders in notebooks if modeling/exploration is a priority.
- **Testing**: pytest, with tests keyed to known textbook results (e.g., infinite well energy levels ∝ n², hydrogen ground state energy = -13.6 eV) rather than just "does it run."
- **CI**: a GitHub Actions workflow running pytest on push — cheap to add once the repo exists, catches regressions as more topics get added.

## Topic coverage (undergrad + grad scope)

Foundations: operators, commutators, expectation values, state normalization, basis/representation changes, density matrices.
1D problems: infinite square well, finite square well, harmonic oscillator, potential barriers/tunneling, delta-function potential.
3D problems: particle in a 3D box, rigid rotor (diatomic molecule model).
Angular momentum & spin: ladder operators, Pauli matrices, addition of angular momentum, spin precession, Bloch sphere.
Central potentials: hydrogen atom (radial equation + spherical harmonics), other central potentials via the shared potentials library.
Semiclassical methods: WKB approximation, Bohr–Sommerfeld quantization.
Perturbation theory: time-independent (non-degenerate and degenerate), time-dependent, Fermi's golden rule.
Variational method.
Scattering theory: Born approximation, partial wave analysis, resonances, cross sections.
Many-body: identical particles (symmetrization, Slater determinants), two-particle entanglement (Bell states, Schmidt decomposition).
Numerical methods: finite-difference discretization + diagonalization, shooting method (Numerov), spectral/basis-set methods (DVR), Crank–Nicolson / split-step Fourier time evolution, variational numerics.

*Deliberately out of scope for now: open quantum systems (Lindblad/decoherence), second quantization / field theory basics, relativistic corrections (fine structure, Dirac equation). Flagged as a possible future extension.*

## Build status

- [x] Design approved
- [x] Repository scaffolded (this file's tree, generated with stub modules + one fully worked example)
- [ ] `infinite_well.py` is fully implemented (module + notebook + test) — everything else in `src/qmkit/` is a stub awaiting implementation
- [ ] Remaining modules filled in one at a time
- [ ] Pushed to GitHub
