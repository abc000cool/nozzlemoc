"""Resolution hardening (RESEARCH_GUIDE.md section 4, weeks 6-8).

Doubles the mesh until every tracked quantity moves by <0.1% between
consecutive levels; the resulting table is the paper's verification
section. Writes data/hardening_convergence.csv.

Cases: the sharp-corner MLN (workhorse Me=2.0, 2.4) and the ideal/TIC
parent (Me=2.5, 3.0). Me=3.0 MLN is stability-limited and excluded: its
theta_max is capped, not converged.

Me=2.4 is swept only to n=320: at n>=480 the design becomes
stability-limited too — the naive cancellation design's stable envelope
TIGHTENS with mesh refinement (Me_achieved caps at 2.379 at n=480, 2.364
at n=640), i.e. the boundary mapped in 12_stability_boundary.py is
resolution-dependent and the design has no mesh-converged stable envelope
near Me=2.4. This is a result for the paper, not a solver defect; the
performance quantities (CF, exit radius, exit rms) are converged to
<0.01% well before the cap bites.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nozzlemoc.thermo import Gas                       # noqa: E402
from nozzlemoc.axisym import design_ideal, design_mln_sharp  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true",
                    help="one extra doubling on every case (slower)")
args = parser.parse_args()

TOL = 1e-3
gas = Gas(1.4)
rows = []


def sweep(case, levels, run):
    """run(level) -> dict of tracked quantities; sweep until all deltas<TOL."""
    prev = None
    for lev in levels:
        t0 = time.perf_counter()
        q = run(lev)
        wall = time.perf_counter() - t0
        deltas = ({k: abs(q[k] - prev[k]) / max(abs(prev[k]), 1e-30)
                   for k in q} if prev else {})
        worst = max(deltas.values()) if deltas else float("nan")
        rows.append(dict(case=case, level=lev, **q,
                         worst_rel_change=worst, wall_time_s=wall))
        flag = "" if not deltas else ("  <-- converged" if worst < TOL else "")
        print(f"  {case:16s} level={lev:5d}  worst change="
              f"{100 * worst:8.4f}%  ({wall:5.1f} s){flag}")
        prev = q
    return prev


MLN_LEVELS = {2.0: [20, 40, 80, 160, 320],
              2.4: [20, 40, 80, 160, 320]}   # n>=480 hits the stability cap
IDEAL_LEVELS = [160, 320, 640, 1280]
if args.full:
    MLN_LEVELS[2.0].append(640)
    IDEAL_LEVELS.append(2560)

print("== sharp-corner MLN ==")
for Me in (2.0, 2.4):
    def run_mln(n, Me=Me):
        d = design_mln_sharp(gas, Me, n=n)
        assert not d.hit_stability_limit
        return dict(theta_max_deg=math.degrees(d.theta_max),
                    length=d.length, exit_radius=d.exit_radius,
                    cf_vac=d.cf_vacuum,
                    exit_M_rms=d.exit_metrics["M_rel_rms"])
    sweep(f"MLN Me={Me}", MLN_LEVELS[Me], run_mln)

print("== ideal (TIC parent) ==")
for Me in (2.5, 3.0):
    def run_ideal(n_axis, Me=Me):
        d = design_ideal(gas, Me, n_axis=n_axis)
        return dict(length=d.length, exit_radius=float(d.wall_r[-1]),
                    cf_vac=float(d.cf_truncation[-1]))
    sweep(f"ideal Me={Me}", IDEAL_LEVELS, run_ideal)

out = ROOT / "data" / "hardening_convergence.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"\nwrote {out}")
