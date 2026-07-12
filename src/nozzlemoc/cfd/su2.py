"""SU2 configuration generation for inviscid (Euler) nozzle verification."""

from __future__ import annotations

import math
from pathlib import Path

from ..thermo import Gas

__all__ = ["inlet_state", "write_su2_config"]


def inlet_state(gas: Gas, M_in: float, p0: float = 1.0e6, T0: float = 300.0,
                R: float = 287.05) -> dict:
    """Dimensional static inlet state for a uniform supersonic inlet."""
    T = T0 * float(gas.T_ratio(M_in))
    p = p0 * float(gas.p_ratio(M_in))
    a = math.sqrt(gas.gamma * R * T)
    return {"T": T, "p": p, "vx": M_in * a, "vy": 0.0, "M": M_in,
            "p0": p0, "T0": T0, "R": R}


_TEMPLATE = """% nozzlemoc auto-generated SU2 configuration (Euler, axisymmetric)
SOLVER= EULER
MATH_PROBLEM= DIRECT
AXISYMMETRIC= YES
RESTART_SOL= NO

FLUID_MODEL= IDEAL_GAS
GAMMA_VALUE= {gamma}
GAS_CONSTANT= {R}

% -- freestream used only for initialization/nondimensionalization
FREESTREAM_TEMPERATURE= {T}
FREESTREAM_PRESSURE= {p}
FREESTREAM_OPTION= TEMPERATURE_FS
MACH_NUMBER= {M}
INIT_OPTION= TD_CONDITIONS

REF_DIMENSIONALIZATION= DIMENSIONAL

MARKER_SUPERSONIC_INLET= ( inlet, {T}, {p}, {vx}, {vy}, 0.0 )
MARKER_SUPERSONIC_OUTLET= ( outlet )
MARKER_EULER= ( wall )
MARKER_SYM= ( axis )
MARKER_PLOTTING= ( wall )
MARKER_MONITORING= ( wall )
MARKER_ANALYZE= ( outlet )
MARKER_ANALYZE_AVERAGE= AREA

NUM_METHOD_GRAD= GREEN_GAUSS
CFL_NUMBER= {cfl}
CFL_ADAPT= {cfl_adapt}
CFL_ADAPT_PARAM= ( 0.5, 1.5, 1.0, {cfl_max} )
ITER= {iters}

CONV_NUM_METHOD_FLOW= {scheme}
JST_SENSOR_COEFF= ( 0.5, 0.02 )
MUSCL_FLOW= {muscl}
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 10

CONV_FIELD= RMS_DENSITY
CONV_RESIDUAL_MINVAL= {conv}
CONV_STARTITER= 10

MESH_FILENAME= {mesh}
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
OUTPUT_FILES= ( RESTART, PARAVIEW, SURFACE_CSV )
VOLUME_OUTPUT= ( COORDINATES, SOLUTION, PRIMITIVE )
CONV_FILENAME= history
VOLUME_FILENAME= flow
SURFACE_FILENAME= surface_flow
OUTPUT_WRT_FREQ= 1000
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, RMS_ENERGY, LIFT, DRAG )
"""


def write_su2_config(path, mesh_filename: str, gas: Gas, M_in: float,
                     p0: float = 1.0e6, T0: float = 300.0, R: float = 287.05,
                     iters: int = 4000, cfl: float = 4.0, cfl_max: float = 50.0,
                     cfl_adapt: bool = True, conv: float = -11.0,
                     scheme: str = "JST") -> Path:
    """Write an SU2 .cfg for the meshes produced by build_nozzle_mesh.

    Fine meshes over sharp-corner nozzles resolve the corner-expansion
    singularity strongly; run those with cfl_adapt=False and a low CFL
    (~1.5) plus more iterations, or the JST run can diverge.
    """
    st = inlet_state(gas, M_in, p0, T0, R)
    muscl = "NO" if scheme.upper() == "JST" else "YES"   # JST is centered
    cfg = _TEMPLATE.format(gamma=gas.gamma, R=R, T=st["T"], p=st["p"],
                           vx=st["vx"], vy=st["vy"], M=M_in, mesh=mesh_filename,
                           iters=iters, cfl=cfl, cfl_max=cfl_max,
                           cfl_adapt="YES" if cfl_adapt else "NO", conv=conv,
                           scheme=scheme, muscl=muscl)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg)
    return path
