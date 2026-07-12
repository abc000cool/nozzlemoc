"""Fig. 5: compressible boundary-layer displacement correction.
Design-mode (Sivells one-shot) correction of an axisymmetric MLN, plus the
self-consistent analysis-mode fixed point on the corrected wall."""
import math

import numpy as np

from _common import plt, savefig
from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_mln_sharp
from nozzlemoc.bl import (FlowConditions, bl_correct_design, selfconsistent_bl)

gas = Gas(1.4)
cond = FlowConditions(p0=2.0e6, T0=300.0, r_t=0.02)   # 20 bar cold-flow air

mln = design_mln_sharp(gas, 3.0, n=50)
out = bl_correct_design(gas, cond, mln.wall_points)
bl = out["bl"]
print("== BL design-mode correction (MLN Me=3, p0=20 bar, r_t=20 mm) ==")
print(f"delta*_exit = {bl.delta_star[-1]:.4f} r_t "
      f"({bl.delta_star[-1]/out['r_inviscid'][-1]*100:.2f}% of r_e)")
print(f"Re_theta exit = {bl.Re_theta[-1]:.0f},  cf exit = {bl.cf[-1]:.2e}")
print(f"thrust-coefficient decrement ~ {bl.dcf_thrust:.4f} "
      f"({bl.dcf_thrust/mln.cf_vacuum*100:.2f}% of CF)")

print("\n== Self-consistent analysis iteration on the corrected wall ==")
sc = selfconsistent_bl(gas, cond, out["x_phys"], out["r_phys"],
                       n_iter=6, n_line=31)
print("  max |delta delta*| per iteration:",
      ", ".join(f"{h:.2e}" for h in sc["history"]))

fig, axs = plt.subplots(1, 3, figsize=(11, 3.1))
axs[0].plot(out["x_inviscid"], out["r_inviscid"], label="inviscid design")
axs[0].plot(out["x_phys"], out["r_phys"], "--", label="physical wall (+d*)")
axs[0].set_xlabel("x / r_t"); axs[0].set_ylabel("r / r_t")
axs[0].set_title("Displacement-corrected contour"); axs[0].legend()
axs[1].plot(bl.x, bl.delta_star, label="delta*")
axs[1].plot(bl.x, bl.theta_mom, label="theta")
axs[1].set_xlabel("x / r_t"); axs[1].set_ylabel("thickness / r_t")
axs[1].set_title("BL integral thicknesses"); axs[1].legend()
axs[2].semilogy(range(1, len(sc["history"]) + 1), sc["history"], "o-")
axs[2].set_xlabel("iteration"); axs[2].set_ylabel("max |d(delta*)|")
axs[2].set_title("Self-consistent fixed point")
savefig(fig, "fig05_bl_correction.png")
