"""SU2 Euler cross-verification pipeline: gmsh meshing, config generation,
and Richardson-extrapolation post-processing."""

from .mesh import build_nozzle_mesh
from .su2 import write_su2_config, inlet_state
from .post import richardson, read_su2_surface_csv, compare_wall_pressure

__all__ = ["build_nozzle_mesh", "write_su2_config", "inlet_state",
           "richardson", "read_su2_surface_csv", "compare_wall_pressure"]
