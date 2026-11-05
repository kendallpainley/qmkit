"""
Central configuration for qmkit: default unit system, grid resolution, and
numerical tolerances shared across the package.

Everything here is a sensible default, not a hard requirement -- individual
functions accept overrides for grid size, tolerance, etc.
"""

# Default number of grid points for 1D position-space discretizations.
DEFAULT_GRID_POINTS = 2000

# Default absolute tolerance used when comparing numerical results to
# analytic ones in tests and convergence checks.
DEFAULT_TOLERANCE = 1e-6

# Default root-finding tolerance for transcendental equations
# (e.g. finite well bound-state energies).
ROOT_FINDER_TOLERANCE = 1e-10
