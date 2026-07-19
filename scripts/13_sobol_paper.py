"""Paper-grade Sobol study (RESEARCH_GUIDE.md section 5, weeks 9-11).

Six inputs over the full coupled geometry+BL pipeline (design_ideal ->
truncate -> momentum-integral BL on the truncated wall):

    Me         design exit Mach of the TIC parent      [2.0, 4.0]
    gamma      ratio of specific heats                 [1.15, 1.40]
    truncation TIC truncation fraction                 [0.4, 1.0]
    p0         stagnation pressure [Pa]                [5e5, 5e6]
    r_t        throat radius [m]                       [0.005, 0.05]
    Tw/Taw     wall-to-adiabatic temperature ratio     [0.5, 1.0]

T0 fixed at 300 K (cold flow). Outputs: delta*_exit (r_t units) and the
BL thrust-coefficient decrement dCF. Both outputs reuse one memoized
evaluation set (identical seed -> identical Saltelli matrices), and
designs are cached on (Me, gamma) so the AB_i columns that only perturb
BL inputs cost no new MOC solve.

Resolution: n_axis=160 (UQ ranks variance shares; the convergence table
in data/hardening_convergence.csv covers discretization error).

Default N=1024 base samples => 8192 evaluations (~15-40 min).
Writes data/sobol_paper.csv and figures/fig10_sobol_paper.png.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from _common import plt, savefig                    # noqa: E402
from nozzlemoc.thermo import Gas                    # noqa: E402
from nozzlemoc.axisym import design_ideal           # noqa: E402
from nozzlemoc.bl import FlowConditions, solve_bl   # noqa: E402
from nozzlemoc.uq import sobol_indices              # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1024, help="base samples N")
args = parser.parse_args()

T0 = 300.0
BOUNDS = [(2.0, 4.0), (1.15, 1.40), (0.4, 1.0),
          (5e5, 5e6), (0.005, 0.05), (0.5, 1.0)]
NAMES = ["Me", "gamma", "truncation", "p0", "r_t", "Tw/Taw"]

_design_cache = {}
_eval_cache = {}
_stats = dict(designs=0, evals=0, t0=time.perf_counter())


def _design(Me, gamma):
    key = (round(Me, 6), round(gamma, 6))
    if key not in _design_cache:
        _design_cache[key] = design_ideal(Gas(gamma), Me, n_axis=160)
        _stats["designs"] += 1
    return _design_cache[key]


def _evaluate(q):
    """-> (delta*_exit [r_t], dCF). Memoized on the rounded sample."""
    key = tuple(round(float(v), 9) for v in q)
    if key in _eval_cache:
        return _eval_cache[key]
    Me, gamma, trunc, p0, r_t, tw_frac = map(float, q)
    gas = Gas(gamma)
    d = _design(Me, gamma)
    k = max(3, int(np.searchsorted(d.wall_x, trunc * d.length)))
    x = d.wall_x[:k]
    r = d.wall_r[:k]
    Mw = np.maximum(d.wall_M[:k], 1.0 + 1e-6)
    th = np.arctan2(np.gradient(r), np.gradient(x))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(r)))])
    m = 0.9 * 0.5 * (gamma - 1.0) * Me ** 2      # recovery, design-Me based
    Tw = tw_frac * T0 * (1 + m) * float(gas.T_ratio(Me))
    bl = solve_bl(gas, FlowConditions(p0=p0, T0=T0, r_t=r_t, Tw=Tw),
                  s, x, r, Mw, th)
    out = (float(bl.delta_star[-1]), float(bl.dcf_thrust))
    _eval_cache[key] = out
    _stats["evals"] += 1
    if _stats["evals"] % 1000 == 0:
        dt = time.perf_counter() - _stats["t0"]
        print(f"  ... {_stats['evals']} evals, {_stats['designs']} designs, "
              f"{dt:.0f} s", flush=True)
    return out


results = {}
for j, output in enumerate(("delta*_exit", "dCF")):
    res = sobol_indices(lambda q, j=j: _evaluate(q)[j], BOUNDS,
                        n_base=args.n, names=NAMES, seed=7)
    results[output] = res
    print(f"== Sobol paper study: {output} (N={args.n}) ==")
    for i, nm in enumerate(NAMES):
        print(f"  {nm:11s} S1={res.S1[i]:+.3f}+-{res.S1_ci[i]:.3f}   "
              f"ST={res.ST[i]:+.3f}+-{res.ST_ci[i]:.3f}")

rows = [dict(output=out, name=nm, S1=res.S1[i], S1_ci=res.S1_ci[i],
             ST=res.ST[i], ST_ci=res.ST_ci[i])
        for out, res in results.items() for i, nm in enumerate(NAMES)]
out_csv = ROOT / "data" / "sobol_paper.csv"
pd.DataFrame(rows).to_csv(out_csv, index=False)
print(f"wrote {out_csv}  ({_stats['designs']} MOC designs, "
      f"{_stats['evals']} BL evaluations)")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
for ax, (out, res) in zip(axs, results.items()):
    xpos = np.arange(len(NAMES))
    ax.bar(xpos - 0.18, res.S1, 0.34, yerr=res.S1_ci, label="S1", capsize=2)
    ax.bar(xpos + 0.18, res.ST, 0.34, yerr=res.ST_ci, label="ST", capsize=2)
    ax.set_xticks(xpos, NAMES, rotation=25, fontsize=8)
    ax.set_title(out)
    ax.legend(fontsize=8)
savefig(fig, "fig10_sobol_paper.png")
