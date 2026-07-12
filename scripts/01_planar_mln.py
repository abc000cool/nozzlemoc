"""Fig. 1 + Anderson Ch. 11 validation: planar minimum-length nozzle.

Checks (printed):
  * theta_max = nu(Me)/2  (18.375 deg at Me=2.4)
  * exit-to-throat height ratio -> A/A* = 2.4030 (Anderson: 2.403)
  * the A/A* = 3 case recovers Me = 2.6374
"""
import math

from _common import plt, savefig
from nozzlemoc.thermo import Gas
from nozzlemoc.planar_mln import design_planar_mln

gas = Gas(1.4)

print("== Planar MLN validation (Anderson Ch. 11) ==")
for Me, n in ((2.4, 200), (2.6374, 200), (3.0, 200)):
    res = design_planar_mln(Me, n=n)
    ar = float(gas.area_ratio(Me))
    print(f"Me={Me:6.4f}  theta_max={math.degrees(res.theta_max):7.3f} deg  "
          f"y_e/y_t={res.exit_height:7.4f}  (A/A*={ar:7.4f}, "
          f"err={abs(res.exit_height - ar)/ar*100:.3f}%)  L={res.length:.3f}")

# characteristic-mesh figure for a small-n case (visual clarity)
res = design_planar_mln(2.4, n=25)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
for trail in res.fan_trails:
    ax.plot(trail[:, 0], trail[:, 1], "-", color="tab:blue", lw=0.5)
for line in res.lines:
    xs = [nd.x for nd in line]
    ys = [nd.y for nd in line]
    ax.plot(xs, ys, "-", color="tab:orange", lw=0.5)
ax.plot(res.wall_x, res.wall_y, "k-", lw=2, label="wall")
ax.plot([res.wall_x[0]], [res.wall_y[0]], "ks", ms=4)
ax.set_xlabel("x / y_t")
ax.set_ylabel("y / y_t")
ax.set_title(f"Planar MLN, Me=2.4, n=25 characteristics "
             f"(theta_max={math.degrees(res.theta_max):.2f} deg)")
ax.legend()
ax.set_aspect("equal")
savefig(fig, "fig01_planar_mln_mesh.png")
