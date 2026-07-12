"""Fig. 2: grid-convergence of the planar MLN exit height and the
axisymmetric solver against exact source flow."""
import math

import numpy as np

from _common import plt, savefig
from nozzlemoc.thermo import Gas
from nozzlemoc.planar_mln import design_planar_mln
from nozzlemoc.unit_process import FlowPoint
from nozzlemoc.axisym import march_direct

gas = Gas(1.4)

# --- planar MLN: |y_e - A/A*| vs n
ns = np.array([10, 25, 50, 100, 200, 400])
ar = float(gas.area_ratio(2.4))
errs = []
for n in ns:
    r = design_planar_mln(2.4, n=int(n))
    errs.append(abs(r.exit_height - ar) / ar)
    print(f"planar n={n:4d}  rel err={errs[-1]:.3e}")

# --- axisymmetric: source-flow march error vs radial resolution
def source_err(npts):
    tan_w = math.tan(math.radians(30.0))
    rr = np.linspace(0.0, 2.0 * tan_w, npts)

    def pt(r):
        R = math.hypot(2.0, r)
        M = gas.mach_from_area_ratio(R * R)
        V = float(gas.V_from_M(M))
        return FlowPoint(2.0, r, V * 2.0 / R, V * r / R)

    ivl = [pt(float(r)) for r in rr]
    ivl[0] = FlowPoint(2.0, 0.0, ivl[0].u, 0.0)
    res = march_direct(gas, lambda x: (x * tan_w, tan_w), x_end=3.0, ivl=ivl)
    e = 0.0
    for p in res.lines[-1]:
        R = math.hypot(p.x, p.r)
        e = max(e, abs(p.M(gas) - gas.mach_from_area_ratio(R * R)))
    return e

ks = np.array([11, 21, 41, 81])
errs_ax = [source_err(int(k)) for k in ks]
for k, e in zip(ks, errs_ax):
    print(f"axisym K={k:3d}  max M err={e:.3e}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))
a1.loglog(ns, errs, "o-")
a1.loglog(ns, errs[0] * (ns[0] / ns) ** 1.0, "k--", lw=0.8, label="~1/n")
a1.set_xlabel("characteristics n")
a1.set_ylabel("|y_e/y_t - A/A*| / (A/A*)")
a1.set_title("Planar MLN exit-height convergence")
a1.legend()
a2.loglog(ks, errs_ax, "s-", color="tab:red")
a2.loglog(ks, errs_ax[0] * (ks[0] / ks) ** 2.0, "k--", lw=0.8, label="~1/K^2")
a2.set_xlabel("radial points K")
a2.set_ylabel("max |M - M_exact|")
a2.set_title("Axisym solver vs exact source flow")
a2.legend()
savefig(fig, "fig02_convergence.png")
