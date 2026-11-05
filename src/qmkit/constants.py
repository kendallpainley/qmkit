"""
Physical constants used throughout qmkit.

Values are sourced from scipy.constants (CODATA). Unless a function's
docstring says otherwise, all qmkit functions expect and return SI units.
"""
from scipy import constants as _c

HBAR = _c.hbar                  # reduced Planck constant, J*s
PLANCK_H = _c.h                 # Planck constant, J*s
ELECTRON_MASS = _c.m_e          # kg
PROTON_MASS = _c.m_p            # kg
ELEMENTARY_CHARGE = _c.e        # C
EPSILON_0 = _c.epsilon_0        # vacuum permittivity, F/m
SPEED_OF_LIGHT = _c.c           # m/s
BOHR_RADIUS = _c.physical_constants["Bohr radius"][0]  # m
RYDBERG_ENERGY_EV = _c.physical_constants[
    "Rydberg constant times hc in eV"
][0]                            # eV
ELECTRON_VOLT = _c.eV           # J per eV, for unit conversion
BOLTZMANN = _c.k                # J/K
ATOMIC_MASS_UNIT = _c.atomic_mass  # kg
