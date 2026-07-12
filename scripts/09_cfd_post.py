"""Post-process SU2 verification runs against the MOC prediction.

Usage: python scripts/09_cfd_post.py cfd_cases/<case>
Expects surface_flow_c.csv / _m.csv / _f.csv (renamed after each SU2 run)
and moc_wall.csv (written by 08_cfd_setup). Prints wall-pressure error
metrics per mesh and the Richardson-extrapolated order/GCI.
"""
import sys
from pathlib import Path

import pandas as pd

from _common import plt, savefig
from nozzlemoc.cfd.post import (compare_wall_pressure, read_su2_surface_csv,
                                richardson)

P0 = 1.0e6     # must match 08_cfd_setup
X_SKIP = 0.6   # exclude the inlet-adjustment region (r_t units)

case = Path(sys.argv[1] if len(sys.argv) > 1 else "cfd_cases/mln_me24")
moc = pd.read_csv(case / "moc_wall.csv")
keep = moc["x"] > moc["x"].min() + X_SKIP
moc = moc[keep]

results = {}
for tag in ("c", "m", "f"):
    f = case / f"surface_flow_{tag}.csv"
    if not f.exists():
        print(f"missing {f} -- run SU2 on case_{tag}.cfg first "
              f"(rename surface_flow.csv accordingly)")
        continue
    su2 = read_su2_surface_csv(f)
    cmp_ = compare_wall_pressure(moc["x"], moc["p_over_p0"], su2, p0=P0)
    results[tag] = cmp_
    print(f"mesh {tag}: n={cmp_['n_pts']}  wall-p rel RMS = "
          f"{cmp_['rel_rms']*100:.3f}%  max = {cmp_['rel_max']*100:.3f}%")

if len(results) == 3:
    rich = richardson(results["f"]["rel_rms"], results["m"]["rel_rms"],
                      results["c"]["rel_rms"])
    print(f"Richardson on RMS error: observed order p={rich['p']:.2f}, "
          f"extrapolated={rich['f_exact']:.2e}, GCI={rich['gci_fine']:.2e}")

if results:
    tag = sorted(results)[0]
    c = results[max(results, key=lambda t: {'c': 0, 'm': 1, 'f': 2}[t])]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(c["x"], c["p_moc"], label="MOC")
    ax.plot(c["x"], c["p_su2"], "--", label="SU2 Euler")
    ax.set_xlabel("x / r_t")
    ax.set_ylabel("p_wall / p0")
    ax.set_title(f"Wall pressure: MOC vs SU2 ({case.name})")
    ax.legend()
    savefig(fig, f"fig08_cfd_{case.name}.png")
