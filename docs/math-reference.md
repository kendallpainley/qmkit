# QM Project — Mathematical Content by Module

Companion to `docs/repository-design.md`. Where that doc lays out the file tree, this one lays out what each module actually computes — the equations, derivations, and numerical methods behind the code.

## core/operators.py

- Position and momentum operators: x̂, p̂ = -iħ d/dx
- Canonical commutation relation: [x̂, p̂] = iħ
- General commutator algebra: [A,B] = AB - BA, linearity, Leibniz rule [AB,C] = A[B,C] + [A,C]B, Jacobi identity
- Ladder (raising/lowering) operators, generalized beyond just the oscillator — reusable machinery for any system with a ladder structure
- Generalized uncertainty principle: ΔA·ΔB ≥ ½|⟨[A,B]⟩|, with ΔxΔp ≥ ħ/2 as the canonical case

## core/states.py

- Normalization: ∫|ψ(x)|² dx = 1
- Inner product ⟨φ|ψ⟩ and expectation value ⟨A⟩ = ⟨ψ|A|ψ⟩
- Probability current: J(x,t) = (ħ/2mi)(ψ*∂ψ/∂x − ψ∂ψ*/∂x), and the continuity equation ∂|ψ|²/∂t + ∂J/∂x = 0
- Ehrenfest's theorem: d⟨A⟩/dt = (i/ħ)⟨[H,A]⟩ + ⟨∂A/∂t⟩ — used to check that classical-like relations (d⟨x⟩/dt = ⟨p⟩/m, etc.) hold on numerical solutions as a sanity test

## core/basis.py

- Position ↔ momentum representation via the Fourier transform: φ(p) = (1/√(2πħ)) ∫ ψ(x) e^(−ipx/ħ) dx
- Consistent grid construction so a discretized wavefunction can be moved between representations with an FFT without aliasing

## core/symmetry.py

- Parity operator: (P̂ψ)(x) = ψ(−x), and classification of eigenfunctions as even/odd
- Translation operator: T̂(a) = e^(−ip̂a/ħ)
- Rotation operator (for angular problems): R̂(θ) = e^(−iL̂θ/ħ)

## core/density_matrix.py

- Density matrix for a pure state: ρ = |ψ⟩⟨ψ|; for a mixed state: ρ = Σ pᵢ|ψᵢ⟩⟨ψᵢ⟩
- Partial trace and reduced density matrices for subsystems
- von Neumann entropy: S = −Tr(ρ ln ρ), used to quantify mixedness/entanglement

## core/symbolic.py

- Symbolic evaluation of commutators and operator identities via sympy, so a result can be derived by hand and cross-checked against the symbolic engine before it's trusted numerically
- Symbolic expectation values and matrix elements for simple trial wavefunctions

## potentials/

- `square_well.py`: infinite well (0 inside, ∞ outside) and finite well (−V₀ inside, 0 outside)
- `harmonic.py`: V(x) = ½mω²x², plus an anharmonic quartic term V(x) = ½mω²x² + λx⁴ for perturbation examples
- `coulomb.py`: V(r) = −e²/(4πε₀r), plus a screened/Yukawa variant V(r) = −(e²/4πε₀r)e^(−r/λ)
- `morse.py`: V(r) = Dₑ(1 − e^(−a(r−rₑ)))² for molecular vibration
- `periodic.py`: Kronig–Penney periodic delta-function lattice, setup for Bloch's theorem / band structure
- `custom.py`: builder + validation utilities for arbitrary user-supplied potentials on a grid

## analytic/infinite_well.py

- Time-independent Schrödinger equation (TISE): −(ħ²/2m) d²ψ/dx² = Eψ, with ψ(0) = ψ(L) = 0
- Eigenfunctions: ψₙ(x) = √(2/L) sin(nπx/L)
- Eigenvalues: Eₙ = n²π²ħ²/(2mL²)
- General time-dependent solution as a superposition: Ψ(x,t) = Σ cₙ ψₙ(x) e^(−iEₙt/ħ)
- ⟨x⟩, ⟨p⟩, ⟨x²⟩, ⟨p²⟩ for both stationary states and superpositions (revival times, etc.)
- **Status: fully implemented** — see `src/qmkit/analytic/infinite_well.py`, `tests/test_analytic.py`, `notebooks/01_infinite_square_well.ipynb`

## analytic/infinite_well_3d.py

- Separable solution: ψ(x,y,z) = ψ_nx(x)·ψ_ny(y)·ψ_nz(z), product of three 1D infinite-well eigenfunctions
- Eigenvalues: E = (ħ²π²/2m)(nx²/Lx² + ny²/Ly² + nz²/Lz²)
- Degeneracy analysis, especially for the cubic box (Lx=Ly=Lz) where distinct (nx,ny,nz) triples can share an energy

## analytic/harmonic_oscillator.py

- Hamiltonian: H = p²/2m + ½mω²x²
- Energy eigenvalues: Eₙ = ħω(n + ½)
- Eigenfunctions in terms of Hermite polynomials: ψₙ(x) = (mω/πħ)^(1/4) · 1/√(2ⁿn!) · Hₙ(√(mω/ħ)x) · e^(−mωx²/2ħ)
- Ladder operator algebra: a = √(mω/2ħ)(x̂ + ip̂/mω), a†, [a,a†] = 1, a|n⟩ = √n|n−1⟩, a†|n⟩ = √(n+1)|n+1⟩
- Coherent states: a|α⟩ = α|α⟩, time evolution α(t) = α(0)e^(−iωt), and their status as minimum-uncertainty, classical-like states

## analytic/finite_well.py

- Piecewise TISE across three regions with matching conditions on ψ and ψ′ at the boundaries
- Transcendental equations for bound-state energies (even and odd parity solutions separately), solved via numerical root-finding rather than closed form
- Comparison of bound-state count to the infinite-well limit as V₀ → ∞

## analytic/tunneling.py

- Step potential: transmission and reflection coefficients T, R as functions of E and V₀
- Rectangular barrier (E < V₀): T = [1 + V₀²sinh²(κa)/(4E(V₀−E))]⁻¹, where κ = √(2m(V₀−E))/ħ
- WKB tunneling approximation for arbitrary barrier shapes: T ≈ exp(−2∫κ(x)dx) between classical turning points

## analytic/delta_potential.py

- Attractive delta well V(x) = −αδ(x): single bound state, E = −mα²/2ħ², ψ(x) = √(mα/ħ²) e^(−mα|x|/ħ²)
- Delta barrier scattering: transmission/reflection coefficients with a discontinuous derivative boundary condition at x=0

## analytic/hydrogen_atom.py

- Radial equation from separating the 3D TISE in spherical coordinates
- Radial wavefunctions Rₙₗ(r) in terms of associated Laguerre polynomials
- Spherical harmonics Yₗᵐ(θ,φ) for the angular part
- Full wavefunction ψₙₗₘ(r,θ,φ) = Rₙₗ(r)·Yₗᵐ(θ,φ)
- Energy levels: Eₙ = −13.6 eV/n² (independent of l, m — degeneracy)
- Radial probability density: P(r) = r²|Rₙₗ(r)|², and ⟨r⟩, ⟨1/r⟩ expectation values

## analytic/angular_momentum.py

- Angular momentum operators L̂ₓ, L̂ᵧ, L̂_z, L̂² and commutation relations [L̂ᵢ,L̂ⱼ] = iħε_ijk L̂_k
- Ladder operators L̂± = L̂ₓ ± iL̂ᵧ, eigenvalue relations L̂²|l,m⟩ = ħ²l(l+1)|l,m⟩, L̂_z|l,m⟩ = ħm|l,m⟩
- Spin-½: Pauli matrices σₓ, σᵧ, σ_z, spin operators S = (ħ/2)σ, spin precession in a magnetic field (Larmor precession)
- Addition of angular momentum: Clebsch–Gordan decomposition of |j₁,j₂;m⟩ into |j,m⟩ basis

## analytic/rigid_rotor.py

- Rotational Hamiltonian H = L²/2I for a diatomic molecule of moment of inertia I
- Energy levels: E_J = ħ²J(J+1)/(2I), (2J+1)-fold degenerate
- Rotational spectra: selection rules and transition energies ΔE = E_{J+1} − E_J

## semiclassical/wkb.py

- WKB wavefunction ansatz and connection formulas across classical turning points
- Quantization condition: ∫p dx = (n + ½)πħ between turning points
- Tunneling probability for arbitrary barrier shape: T ≈ exp(−2∫κ(x)dx)

## semiclassical/bohr_sommerfeld.py

- Bohr–Sommerfeld quantization: ∮p dx = (n + ½)h, compared against exact results (e.g. the harmonic oscillator) to show where the semiclassical approximation is exact vs. approximate

## numerical/finite_difference.py

- Discretized second derivative: d²ψ/dx² ≈ (ψᵢ₊₁ − 2ψᵢ + ψᵢ₋₁)/Δx²
- Construction of the discretized Hamiltonian as a tridiagonal matrix, solved via eigenvalue decomposition (`scipy.linalg.eigh_tridiagonal` or similar)
- Convergence testing: comparing discretized eigenvalues against analytic results (infinite well, oscillator) as Δx → 0

## numerical/shooting_method.py

- Outward numerical integration of the TISE from a boundary, adjusting trial energy E until the boundary condition on the far side is satisfied (bisection/root-finding on the "shooting" mismatch)
- Numerov's method for higher-order accuracy: ψₙ₊₁(1 + h²k²ₙ₊₁/12) = 2ψₙ(1 − 5h²k²ₙ/12) − ψₙ₋₁(1 + h²k²ₙ₋₁/12)

## numerical/time_evolution.py

- Time-dependent Schrödinger equation: iħ ∂Ψ/∂t = ĤΨ
- Crank–Nicolson scheme (unitary, unconditionally stable): (1 + iĤΔt/2ħ)Ψⁿ⁺¹ = (1 − iĤΔt/2ħ)Ψⁿ
- Split-step Fourier method: alternately propagate the kinetic term in momentum space (via FFT) and the potential term in position space over each small time step
- Norm conservation (∫|Ψ|²dx = const) used as a built-in correctness check on every propagator

## numerical/variational.py

- Variational principle: E[ψ_trial] = ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩ ≥ E₀, with equality only at the true ground state
- Parameterized trial wavefunctions, numerical minimization of E(α) over trial parameters
- Rayleigh–Ritz method: expand the trial state in a finite basis, reduce to a generalized matrix eigenvalue problem

## numerical/spectral_methods.py

- Discrete variable representation (DVR): construct position and kinetic-energy operators in a localized grid basis derived from an underlying orthogonal polynomial basis
- Harmonic-oscillator basis expansion: represent an arbitrary Hamiltonian in the eigenbasis of a nearby harmonic oscillator and diagonalize the resulting matrix

## numerical/utils.py

- Shared grid construction (uniform position-space grids, momentum-space companions)
- Generic root-finding wrappers (for shooting-method and finite-well transcendental equations)
- Eigensolver convenience wrappers standardizing output format across `finite_difference.py`, `spectral_methods.py`

## perturbation/time_independent.py

- First-order energy correction: Eₙ⁽¹⁾ = ⟨n⁽⁰⁾|H′|n⁽⁰⁾⟩
- Second-order energy correction: Eₙ⁽²⁾ = Σ_{m≠n} |⟨m⁽⁰⁾|H′|n⁽⁰⁾⟩|² / (Eₙ⁽⁰⁾ − Eₘ⁽⁰⁾)
- First-order wavefunction correction as a sum over unperturbed states
- Degenerate perturbation theory: diagonalizing H′ within the degenerate subspace to find the "good" basis

## perturbation/time_dependent.py

- Interaction picture and the Dyson series for the time evolution operator
- First-order transition amplitude: cₙ⁽¹⁾(t) = (−i/ħ)∫dt′ ⟨n|H′(t′)|i⟩ e^(iω_ni t′)
- Fermi's golden rule: Γ = (2π/ħ)|⟨f|H′|i⟩|² ρ(E_f)
- Rabi oscillations for a driven two-level system (exact solution, not just perturbative)

## scattering/born_approximation.py

- Scattering amplitude in the first Born approximation: f(θ) = −(m/2πħ²) ∫ e^(−iq·r′) V(r′) d³r′
- Differential cross section: dσ/dΩ = |f(θ)|²

## scattering/partial_waves.py

- Partial wave expansion of the scattering wavefunction: ψ ~ e^(ikz) + f(θ)e^(ikr)/r
- Phase shifts δₗ and the partial-wave scattering amplitude: f(θ) = (1/k)Σ(2l+1)e^(iδₗ)sin(δₗ)Pₗ(cosθ)
- Total cross section via the optical theorem: σ = (4π/k²)Σ(2l+1)sin²δₗ

## scattering/resonances.py

- Breit–Wigner resonance lineshape: σ(E) ∝ Γ²/4 / [(E−E_R)² + Γ²/4] near a resonance energy E_R with width Γ
- Rapid phase-shift variation (δₗ passing through π/2) as the signature of a resonance in partial wave analysis

## many_body/identical_particles.py

- Symmetrization (bosons) and antisymmetrization (fermions) of two-particle wavefunctions
- Slater determinants for N-fermion antisymmetrized states
- Exchange energy and its role in enforcing the Pauli exclusion principle

## many_body/two_particle_systems.py

- Entangled two-particle states, e.g. the singlet |01⟩ − |10⟩ vs. product states
- Bell states as the maximally entangled two-qubit basis
- Schmidt decomposition of a bipartite state and the Schmidt number as an entanglement measure

## visualization/plots.py and animations.py

- Probability density |ψ(x)|² and radial probability density 4πr²|Rₙₗ(r)|² for the hydrogen atom
- Energy level diagrams drawn directly from each `analytic/` module's eigenvalue formulas
- Time-evolution animations driven by `numerical/time_evolution.py` output (wavepacket spreading, tunneling through a barrier, Rabi flopping)

## visualization/bloch_sphere.py

- Bloch sphere parametrization of a spin-½ state from spinor components: (θ,φ) = (2·arccos(|c₀|), arg(c₁) − arg(c₀))
- Rendering spin precession / Rabi flopping trajectories as paths on the sphere

## Testing implications

Every `analytic/` formula above is a direct target for a pytest assertion against a known textbook number (e.g. hydrogen ground state = −13.6 eV, oscillator zero-point energy = ħω/2). Every `numerical/` method should have a test that drives it toward the matching `analytic/` case in the appropriate limit and checks convergence, not just that it runs without error.
