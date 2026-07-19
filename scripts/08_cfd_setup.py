"""Generate SU2 verification cases: meshes at 3 refinements + configs.

Cases: axisymmetric MLN (Me=2.4), 70%-truncated ideal (Me=3), Rao TOP
(eps matched to Me=3). Writes cfd_cases/<case>/mesh_{c,m,f}.su2 + case.cfg
and a moc_wall.csv with the MOC wall-pressure prediction for 09_cfd_post.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from _common import ROOT
from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_ideal, design_mln_sharp, march_direct
from nozzlemoc.contours import rao_top_contour
from nozzlemoc.cfd.mesh import build_nozzle_mesh
from nozzlemoc.cfd.su2 import write_su2_config

gas = Gas(1.4)
P0, T0 = 1.0e6, 300.0
CASEDIR = ROOT / "cfd_cases"

def export(name, wall_x, wall_r, M_in, x_in, moc_wall_df):
    d = CASEDIR / name
    d.mkdir(parents=True, exist_ok=True)
    # finer meshes resolve the corner/throat expansion more sharply and need
    # conservative time-stepping (fixed low CFL, more iterations)
    # fine meshes: CFL adaptation ON -- at fixed CFL=1.0 the top80 fine
    # mesh limit-cycles at rms[Rho] ~ -2.4 (curvature discontinuity at the
    # bell's arc/Bezier junction); with adaptation all fine cases reach
    # the -11 target (mln/tic also converge without it).
    for tag, nx, nr, cfl, adapt, iters in (
            ("c", 100, 30, 4.0, True, 4000),
            ("m", 200, 60, 1.5, False, 12000),
            ("f", 400, 120, 1.0, True, 60000)):
        build_nozzle_mesh(wall_x, wall_r, d / f"mesh_{tag}.su2",
                          x_in=x_in, nx=nx, nr=nr)
        write_su2_config(d / f"case_{tag}.cfg", f"mesh_{tag}.su2", gas,
                         M_in=M_in, p0=P0, T0=T0, cfl=cfl, cfl_adapt=adapt,
                         iters=iters)
    moc_wall_df.to_csv(d / "moc_wall.csv", index=False)
    print(f"  {name}: meshes c/m/f + configs written to {d}")

print("== exporting CFD verification cases ==")

# NOTE on inlets: SU2 gets a UNIFORM slightly-supersonic inlet, so the
# domain must start where the MOC flow is nearly uniform. For the
# sharp-corner MLN that is the sonic throat plane itself (M_in ~ 1.05
# approximates the sonic line; SU2 then resolves the corner expansion);
# for the ideal contour, the Sauer startline station (M ~ 1.15). The
# first ~0.5 r_t after the inlet is excluded from the wall-pressure
# comparison in 09_cfd_post (inlet-adjustment region).

# 1) axisymmetric MLN Me=2.4 -- inlet at the throat plane
mln = design_mln_sharp(gas, 2.4, n=50)
pp0 = np.array([gas.rho_bar_from_V(p.u, p.v) ** gas.gamma
                for p in mln.wall_points])
export("mln_me24", mln.wall_x, mln.wall_r,
       M_in=1.05, x_in=1e-4,
       moc_wall_df=pd.DataFrame({"x": [p.x for p in mln.wall_points],
                                 "p_over_p0": pp0}))

# 2) 70% truncated ideal Me=3 -- inlet at the startline station (M ~ 1.15)
ideal = design_ideal(gas, 3.0, n_axis=320)
xt, rt_, cf_t, _ = ideal.truncate(0.7)
k = len(xt)
pp0 = np.array([gas.rho_bar_from_V(p.u, p.v) ** gas.gamma
                for p in ideal.wall_points[:k]])
export("tic70_me30", xt, rt_,
       M_in=1.15, x_in=float(xt[0]),
       moc_wall_df=pd.DataFrame({"x": xt, "p_over_p0": pp0}))

# 3) Rao TOP bell. Rc_throat=2.0, NOT the atlas's relaxed 1.0: at Rc=1
# (the Sauer validity edge) the transonic startline is strongly curved,
# so the UNIFORM-state SU2 inlet and the MOC march start from
# inconsistent states -- the first run of this case showed a systematic
# ~32% wall-p offset from exactly that. At Rc=2 Sauer is comfortably
# valid and the startline nearly uniform, so both solvers see the same
# problem (verification needs consistency, not the nominal 0.382 arc).
eps = float(gas.area_ratio(3.0))
bell = rao_top_contour(eps, 0.8, Rc_throat=2.0)
dm = march_direct(gas, bell.wall_fn(), x_end=float(bell.x[-1]) * 0.995,
                  Rc=2.0, n_line=35, M_ivl=1.08)
xw, pw = dm.wall_pressure()
# Inlet at the GEOMETRIC THROAT PLANE with M=1.05, exactly like the MLN
# case -- not at the startline axis station: a vertical uniform-M plane
# there cuts through the curved transonic region (wall already M~1.4),
# over-feeds mass flow by a few percent, and shifts the whole downstream
# wall-pressure level (~14% with Rc=2, ~32% with Rc=1 -- both observed).
export("top80_me30", bell.x, bell.r,
       M_in=1.05, x_in=1e-4,
       moc_wall_df=pd.DataFrame({"x": xw, "p_over_p0": pw}))

print(f"""
Next steps (see RESEARCH_GUIDE.md):
  1. install SU2 (https://su2code.github.io) and put SU2_CFD on PATH
  2. cd cfd_cases/<case> && SU2_CFD case_c.cfg   (then _m, _f)
     rename each surface_flow.csv to surface_flow_<tag>.csv
  3. python scripts/09_cfd_post.py cfd_cases/<case>
""")
