"""Fig. 3 + headline physics result: the planar half-turning theorem fails in
axisymmetric flow. Prints theta_max (axisymmetric, converged) vs nu(Me)/2 and
plots contours + exit Mach profiles."""
import math

import numpy as np

from _common import plt, savefig
from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_mln_sharp
from nozzlemoc.planar_mln import design_planar_mln

gas = Gas(1.4)

print("== Sharp-corner MLN: axisymmetric vs planar half-turning ==")
print(f"{'Me':>5} {'M_ach':>6} {'th_max axi':>11} {'nu(Me)/2':>9} {'ratio':>6} "
      f"{'L_axi':>7} {'L_pl':>7} {'exit rms':>9} {'CF':>7} {'CF_1d':>7}")
results = {}
for Me in (2.0, 2.4, 3.0):
    axi = design_mln_sharp(gas, Me, n=50)
    pl = design_planar_mln(Me, n=200)
    results[Me] = (axi, pl)
    lim = " (stability-limited)" if axi.hit_stability_limit else ""
    print(f"{Me:5.2f} {axi.Me_achieved:6.3f} {math.degrees(axi.theta_max):11.3f} "
          f"{math.degrees(axi.theta_max_planar):9.3f} "
          f"{axi.theta_max / axi.theta_max_planar:6.3f} "
          f"{axi.length:7.3f} {pl.length:7.3f} "
          f"{axi.exit_metrics['M_rel_rms']:9.4f} "
          f"{axi.cf_vacuum:7.4f} {gas.cf_vacuum_1d(Me):7.4f}{lim}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3.2))
for Me, (axi, pl) in results.items():
    l, = a1.plot(axi.wall_x, axi.wall_r, "-", label=f"axi Me={Me}")
    a1.plot(pl.wall_x, pl.wall_y, "--", color=l.get_color(), lw=0.9,
            label=f"planar Me={Me}")
a1.set_xlabel("x / r_t")
a1.set_ylabel("r / r_t")
a1.set_title("Sharp-corner MLN walls: axisymmetric vs planar")
a1.legend(fontsize=7)
a1.set_aspect("equal")

axi24 = results[2.4][0]
term = axi24.lines[-1]
a2.plot([p.M(gas) for p in term], [p.r for p in term], "o-", ms=2)
a2.axvline(2.4, color="k", ls="--", lw=0.8, label="target Me")
a2.set_xlabel("M along terminal characteristic")
a2.set_ylabel("r / r_t")
a2.set_title("Residual exit nonuniformity (Me=2.4)")
a2.legend()
savefig(fig, "fig03_axisym_mln.png")
