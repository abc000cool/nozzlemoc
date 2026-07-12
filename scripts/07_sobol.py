"""Fig. 7: Sobol sensitivity indices.

(a) Fast boundary-layer study: {p0, T0, r_t, Tw/Taw} -> delta*_exit on a
    fixed Me=3 MLN (N=512 base samples; ~seconds).
(b) Geometry study: {Me, gamma, truncation} -> (length, C_F) via
    design_ideal (expensive; N small by default, use --full for paper runs).
"""
import argparse

import numpy as np

from _common import plt, savefig
from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_ideal, design_mln_sharp
from nozzlemoc.bl import FlowConditions, edge_from_wallpoints, solve_bl
from nozzlemoc.uq import sobol_indices

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true")
args = parser.parse_args()

gas = Gas(1.4)

# ---------------- (a) BL Sobol on a fixed design
mln = design_mln_sharp(gas, 3.0, n=40)
s, x, r, Me_w, th_w = edge_from_wallpoints(gas, mln.wall_points)

def bl_model(q):
    p0, T0, r_t, tw_frac = q
    m = 0.9 * 0.5 * gas.gm1 * 9.0
    Tw = tw_frac * float(T0) * (1 + m) * float(gas.T_ratio(3.0))
    cond = FlowConditions(p0=p0, T0=T0, r_t=r_t, Tw=Tw)
    bl = solve_bl(gas, cond, s, x, r, Me_w, th_w)
    return bl.delta_star[-1]

bounds_bl = [(5e5, 5e6),      # p0 [Pa]
             (250.0, 600.0),  # T0 [K]
             (0.005, 0.05),   # r_t [m]
             (0.5, 1.0)]      # Tw / Taw
names_bl = ["p0", "T0", "r_t", "Tw/Taw"]
res_bl = sobol_indices(bl_model, bounds_bl, n_base=512 if not args.full else 2048,
                       names=names_bl, seed=1)
print("== Sobol (a): delta*_exit on fixed Me=3 MLN ==")
for i, nm in enumerate(names_bl):
    print(f"  {nm:8s} S1={res_bl.S1[i]:+.3f}+-{res_bl.S1_ci[i]:.3f}   "
          f"ST={res_bl.ST[i]:+.3f}+-{res_bl.ST_ci[i]:.3f}")

# ---------------- (b) geometry Sobol via design_ideal
def geo_model_factory(output):
    cache = {}

    def model(q):
        Me, gamma, trunc = float(q[0]), float(q[1]), float(q[2])
        key = (round(Me, 4), round(gamma, 4))
        if key not in cache:
            cache[key] = design_ideal(Gas(gamma), Me, n_axis=140)
        ideal = cache[key]
        xt, rt_, cf_t, _ = ideal.truncate(trunc)
        return float(xt[-1]) if output == "length" else cf_t
    return model

bounds_geo = [(2.0, 4.0), (1.15, 1.4), (0.4, 1.0)]
names_geo = ["Me", "gamma", "truncation"]
n_geo = 64 if not args.full else 512
print(f"\n== Sobol (b): geometry ({n_geo * 5} model evals, cached designs) ==")
res_len = sobol_indices(geo_model_factory("length"), bounds_geo,
                        n_base=n_geo, names=names_geo, seed=2)
res_cf = sobol_indices(geo_model_factory("cf"), bounds_geo,
                       n_base=n_geo, names=names_geo, seed=2)
for lbl, r_ in (("length", res_len), ("C_F", res_cf)):
    print(f"  output: {lbl}")
    for i, nm in enumerate(names_geo):
        print(f"    {nm:11s} S1={r_.S1[i]:+.3f}  ST={r_.ST[i]:+.3f}")

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
for ax_, res_, names_, title in (
        (axs[0], res_bl, names_bl, "delta*_exit (BL)"),
        (axs[1], res_len, names_geo, "length (geometry)"),
        (axs[2], res_cf, names_geo, "C_F (geometry)")):
    xpos = np.arange(len(names_))
    ax_.bar(xpos - 0.18, res_.S1, 0.34, label="S1")
    ax_.bar(xpos + 0.18, res_.ST, 0.34, label="ST")
    ax_.set_xticks(xpos, names_, rotation=20)
    ax_.set_title(title)
    ax_.legend(fontsize=7)
savefig(fig, "fig07_sobol.png")
