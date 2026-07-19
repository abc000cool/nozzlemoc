"""Sharp-corner MLN stability boundary vs gamma (RESEARCH_GUIDE.md sec. 4).

The naive wave-cancellation MLN design fails above a gamma-dependent exit
Mach: the characteristic mesh folds at the corner and the theta_max secant
iteration hits its cap (``hit_stability_limit``). This script bisects the
highest achievable design Me for each gamma — a quantified statement about
naive cancellation designs that is one of the paper's results.

Writes data/stability_boundary.csv and figures/fig09_stability_boundary.png.
A resolution check at gamma=1.4 (n = 40/80/160) is included so the boundary
is reported as a converged quantity, not a mesh artifact.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from _common import plt, savefig  # noqa: E402
from nozzlemoc.thermo import Gas  # noqa: E402
from nozzlemoc.axisym import design_mln_sharp  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=80, help="fan characteristics")
args = parser.parse_args()

GAMMAS = (1.15, 1.20, 1.25, 1.30, 1.40, 1.67)


def stable(gas, Me, n):
    try:
        return not design_mln_sharp(gas, Me, n=n).hit_stability_limit
    except Exception:
        return False


def boundary(gamma, n, lo=1.5, hi=8.0, iters=24):
    """Largest design Me for which the cancellation design stays stable."""
    gas = Gas(gamma)
    if not stable(gas, lo, n):
        return float("nan")
    while stable(gas, hi, n):        # boundary above bracket? extend
        lo, hi = hi, hi * 1.5
        if hi > 30:
            return float("inf")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if stable(gas, mid, n):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


rows = []
print("== resolution check (gamma=1.4) ==")
for n in (40, 80, 160):
    Me_max = boundary(1.4, n)
    print(f"  n={n:4d}: Me_max = {Me_max:.4f}")
    rows.append(dict(gamma=1.4, n=n, Me_max=Me_max, kind="resolution_check"))

print("== boundary vs gamma ==")
gs, ms = [], []
for gamma in GAMMAS:
    Me_max = boundary(gamma, args.n)
    gas = Gas(gamma)
    d = design_mln_sharp(gas, Me_max * 0.995, n=args.n)
    print(f"  gamma={gamma:.2f}: Me_max = {Me_max:.4f}  "
          f"(theta_max at boundary = {math.degrees(d.theta_max):.2f} deg, "
          f"nu(Me)/2 = {math.degrees(0.5 * float(gas.prandtl_meyer(Me_max))):.2f} deg)")
    rows.append(dict(gamma=gamma, n=args.n, Me_max=Me_max, kind="boundary",
                     theta_max_deg=math.degrees(d.theta_max),
                     half_nu_deg=math.degrees(
                         0.5 * float(gas.prandtl_meyer(Me_max)))))
    gs.append(gamma)
    ms.append(Me_max)

out = ROOT / "data" / "stability_boundary.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"wrote {out}")

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(gs, ms, "o-", color="tab:red")
ax.set_xlabel(r"$\gamma$")
ax.set_ylabel(r"max stable design $M_e$")
ax.set_title("Sharp-corner MLN: stability boundary of naive cancellation")
ax.grid(alpha=0.3)
savefig(fig, "fig09_stability_boundary")
