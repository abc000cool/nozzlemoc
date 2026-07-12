"""Fig. 4: Sivells-type ideal (uniform-exit) contour and the TIC family.
Prints exit metrics and internal-consistency checks; plots the contour, wall
Mach distribution, and the C_F-vs-length truncation trade."""
import math

import numpy as np

from _common import plt, savefig
from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_ideal

gas = Gas(1.4)

print("== Ideal (TIC-parent) contours ==")
ideals = {}
for Me in (2.5, 3.0):
    res = design_ideal(gas, Me, n_axis=320)
    ideals[Me] = res
    r1d = math.sqrt(float(gas.area_ratio(Me)))
    print(f"Me={Me}: L={res.length:.3f}  r_e={res.exit_radius:.4f} "
          f"(1D {r1d:.4f}, err {abs(res.exit_radius - r1d)/r1d*100:.2f}%)  "
          f"exit rms={res.exit_metrics['M_rel_rms']:.2e}  "
          f"CF={res.cf_vacuum:.4f} (1D {gas.cf_vacuum_1d(Me):.4f})  "
          f"slope-consistency={res.slope_consistency:.4f} rad")

fig, axs = plt.subplots(1, 3, figsize=(11, 3.1))
for Me, res in ideals.items():
    axs[0].plot(res.wall_x, res.wall_r, label=f"Me={Me}")
    axs[1].plot(res.wall_x, res.wall_M, label=f"Me={Me}")
    axs[2].plot(res.wall_x, res.cf_truncation, label=f"Me={Me}")
axs[0].set_xlabel("x / r_t"); axs[0].set_ylabel("r_w / r_t")
axs[0].set_title("Ideal contour (TIC parent)"); axs[0].legend()
axs[1].set_xlabel("x / r_t"); axs[1].set_ylabel("wall Mach")
axs[1].set_title("Wall Mach distribution"); axs[1].legend()
axs[2].set_xlabel("truncation length x_c / r_t")
axs[2].set_ylabel("vacuum C_F at cut")
axs[2].set_title("TIC truncation trade (C_F vs length)"); axs[2].legend()
savefig(fig, "fig04_ideal_tic.png")

res = ideals[3.0]
for frac in (0.4, 0.6, 0.8, 1.0):
    x, r, cf, Mw = res.truncate(frac)
    print(f"  TIC {frac:.0%}: L={x[-1]:7.3f}  r_e={r[-1]:6.3f}  "
          f"CF={cf:.4f} ({cf / res.cf_vacuum:6.2%} of full)")
