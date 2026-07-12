"""nozzlemoc: reproducible Method-of-Characteristics supersonic nozzle design.

Planar and axisymmetric MOC, minimum-length and truncated-ideal contours,
Rao thrust-optimized-parabola geometry, compressible boundary-layer
displacement correction, Pareto atlas generation, and Sobol sensitivity
analysis.

Nondimensional conventions used throughout the solver core:
  * lengths are scaled by the throat radius r_t (planar: half-height y_t)
  * velocities are scaled by the critical speed of sound a*
  * density is scaled by the stagnation density rho_0
  * pressure is scaled by rho_0 * a*^2  (so p0_bar = (gamma+1)/(2*gamma))
"""

__version__ = "0.1.0"

from .thermo import Gas
from .unit_process import FlowPoint

__all__ = ["Gas", "FlowPoint", "__version__"]
