"""External validation anchors (RESEARCH_GUIDE.md section 3, weeks 3-5).

Three independent anchors, each printed as table rows and appended to
data/external_validation.csv:

(a) UT Austin / NASA MSFC sub-scale TIC nozzle (Martelli et al.,
    arXiv:1906.08500, sec. 2.1): r_t = 19.0 mm, r_e = 117.43 mm,
    L = 350.52 mm, A_e/A* = 38, design Me = 5.58. The paper gives no
    parent-design details, so we solve for the (parent Mach, centerline
    length) pair whose ideal contour, truncated at r = r_e, reproduces L.
    The non-fitted output is the wall Mach at the truncation plane.

(b) Sivells CONTUR (AEDC-TR-78-63; aldorona/contur build) Mach-4
    axisymmetric case. Design-side wall shapes are NOT comparable
    point-by-point (the uniform-exit design problem is non-unique and
    CONTUR's centerline prescription differs from our quintic — see
    DERIVATIONS.md), so the like-for-like check is analysis mode: march
    our direct MOC through CONTUR's inviscid contour and compare wall
    Mach distributions. Endpoint (exit-radius) agreement is also shown.

(c) Cross-code planar MLN at Me = 2.4 vs xavierdechamps/
    Nozzle_MOC_supersonic (tan-slope-corrected transliteration, n=100)
    and AeroMOC's planar ideal nozzle (documented +2% exit-height issue).

(d) NACA TN-2711 (Beckwith, Ridyard & Cromer 1952) Mach-10 nozzle,
    Table V phi=0 meridian (public-domain US government work): direct
    MOC analysis through the tabulated inviscid wall must recover the
    design test-section Mach 10.068.

Inputs for (b)/(c) live under external/ (gitignored); regenerate them by
building/running the external codes as documented in the CSV headers.
Sections whose inputs are missing are skipped with a notice.
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nozzlemoc.thermo import Gas                        # noqa: E402
from nozzlemoc.axisym import design_ideal, march_direct  # noqa: E402
from nozzlemoc.planar_mln import design_planar_mln       # noqa: E402

EXT = ROOT / "external" / "results"
OUT = ROOT / "data" / "external_validation.csv"

# UT Austin TIC spec (arXiv:1906.08500 sec. 2.1), throat-radius units
UT_RE, UT_L = 117.43 / 19.0, 350.52 / 19.0
CONTUR_CSV = EXT / "contur_mach4_axisymmetric.csv"
CONTUR_YT_IN = 3.7417            # CONTUR throat radius y* [inch]
XDMOC_CSV = EXT / "nozzlemocsup_planar_mln_M2.4_n100_tanslope_fix.csv"
AEROMOC_CSV = EXT / "aeromoc_planar_ideal_M2.4.csv"

rows = []


def note(anchor, quantity, ours, ref, unit=""):
    dev = (ours - ref) / ref if ref else float("nan")
    rows.append(dict(anchor=anchor, quantity=quantity, ours=ours,
                     reference=ref, rel_dev=dev))
    print(f"  {quantity:38s} ours={ours:10.4f}  ref={ref:10.4f} {unit:3s}"
          f"  dev={100 * dev:+.3f}%")


def read_ext_csv(path):
    lines = [l for l in open(path) if not l.startswith("#")]
    return list(csv.DictReader(lines))


def cut_at_radius(d, re):
    """(x, wall M) where the wall reaches radius re (linear interp)."""
    x, r = d.wall_x, d.wall_r
    if r[-1] < re:
        return None, None
    k = int(np.searchsorted(r, re))
    f = (re - r[k - 1]) / (r[k] - r[k - 1])
    return (x[k - 1] + f * (x[k] - x[k - 1]),
            float(d.wall_M[k - 1] + f * (d.wall_M[k] - d.wall_M[k - 1])))


# ----------------------------------------------------------------- (a)
print("== (a) UT Austin / NASA MSFC TIC (arXiv:1906.08500) ==")
gas = Gas(1.4)
Md = 6.5
lo, hi = 6.0, 30.0            # centerline-length bisection (x_cut monotone up)
for _ in range(28):
    mid = 0.5 * (lo + hi)
    d = design_ideal(gas, Md, x_uniform=mid, n_axis=400)
    xc, _ = cut_at_radius(d, UT_RE)
    if xc is None or xc > UT_L:
        hi = mid
    else:
        lo = mid
xu = 0.5 * (lo + hi)
d = design_ideal(gas, Md, x_uniform=xu, n_axis=400)
xc, Mw = cut_at_radius(d, UT_RE)
print(f"  parent design: Md={Md}, x_uniform={xu:.3f} r_t (solved)")
note("ut_austin_tic", "L/r_t at r_e/r_t=6.1805", xc, UT_L)
note("ut_austin_tic", "wall Mach at truncation", Mw,
     float(gas.mach_from_area_ratio((UT_RE) ** 2)))
print("  (reference Mach is the quasi-1D value at eps=38.2; the paper's "
      "quoted design Me=5.58 is\n   also quasi-1D. Wall Mach < mean Mach "
      "at a TIC cut, so a deficit here is physical;\n   the stable "
      "non-fitted result across parents Md=6.3-6.8 is wall M = 4.9-5.0.)")

# ----------------------------------------------------------------- (b)
print("\n== (b) Sivells CONTUR, Mach-4 axisymmetric ==")
if CONTUR_CSV.exists():
    recs = read_ext_csv(CONTUR_CSV)
    x_in = np.array([float(r["x_in"]) for r in recs])
    r_in = np.array([float(r["r_inviscid_in"]) for r in recs])
    Mw_c = np.array([float(r["mach_wall"]) for r in recs])
    k0 = int(np.argmin(r_in))
    xc_ = (x_in - x_in[k0]) / CONTUR_YT_IN
    rc_ = r_in / CONTUR_YT_IN

    from scipy.interpolate import PchipInterpolator
    pch = PchipInterpolator(xc_, rc_)
    dpch = pch.derivative()
    res = march_direct(gas, lambda x: (float(pch(x)), float(dpch(x))),
                       x_end=float(xc_[-1]) - 0.05, Rc=6.0, n_line=61)
    xw, rw, Mw_o, _ = res.wall_arrays()
    mask = (xc_ > 1.0) & (xc_ < xw[-1])
    M_ours = np.interp(xc_[mask], xw, Mw_o)
    dev = (M_ours - Mw_c[mask]) / Mw_c[mask]
    note("contur_m4", "wall-Mach RMS dev (analysis) [%]",
         100 * float(np.sqrt(np.mean(dev ** 2))), 1.0)  # ref: 1% target
    note("contur_m4", "exit wall Mach (analysis)", float(M_ours[-1]),
         float(Mw_c[mask][-1]))
    d4 = design_ideal(gas, 4.0, Rc=6.0, x_uniform=26.0, n_axis=600)
    note("contur_m4", "design exit radius r_e/r_t", float(d4.wall_r[-1]),
         float(rc_[-1]))
else:
    print(f"  SKIPPED: {CONTUR_CSV} missing (build/run CONTUR first)")

# ----------------------------------------------------------------- (c)
print("\n== (c) cross-code planar MLN, Me=2.4 ==")
ours = design_planar_mln(2.4, n=100)
ar = float(gas.area_ratio(2.4))
if XDMOC_CSV.exists():
    recs = read_ext_csv(XDMOC_CSV)
    y_ext = max(float(r["y"]) for r in recs)
    note("xdechamps_mln", "exit half-height / h*", ours.exit_height, y_ext)
    note("xdechamps_mln", "exit half-height vs isentropic", y_ext, ar)
else:
    print(f"  SKIPPED: {XDMOC_CSV} missing")
if AEROMOC_CSV.exists():
    recs = read_ext_csv(AEROMOC_CSV)
    y_ext = max(float(r["y"]) for r in recs)
    note("aeromoc_ideal", "exit half-height / h* (ideal, doc'd +2%)",
         ours.exit_height, y_ext)
else:
    print(f"  SKIPPED: {AEROMOC_CSV} missing")

# ----------------------------------------------------------------- (d)
print("\n== (d) NACA TN-2711 Mach-10 nozzle (Table V, phi=0) ==")
TN2711_CSV = ROOT / "tests" / "data" / "naca_tn2711_tableV_phi0.csv"
if TN2711_CSV.exists():
    from scipy.interpolate import PchipInterpolator
    recs = read_ext_csv(TN2711_CSV)
    x = np.array([float(r["x_rcr"]) for r in recs])
    R = np.array([float(r["R_rcr"]) for r in recs])
    k0 = int(np.argmin(R))
    rt = R[k0]
    note("naca_tn2711", "exit R/r_t vs quasi-1D at M=10.068",
         float(R[-1] / rt), math.sqrt(float(gas.area_ratio(10.068))))
    xs = (x[k0:] - x[k0]) / rt
    rs = R[k0:] / rt
    xa = (x[k0 - 1:k0 + 2] - x[k0]) / rt
    Rc = 1.0 / (2 * np.polyfit(xa, R[k0 - 1:k0 + 2] / rt, 2)[0])
    pch = PchipInterpolator(xs, rs)
    dp = pch.derivative()
    res = march_direct(gas, lambda t: (float(pch(t)), float(dp(t))),
                       x_end=float(xs[-1]) - 1.0, Rc=Rc, n_line=41)
    xw, _, Mw, _ = res.wall_arrays()
    note("naca_tn2711", "wall Mach at nozzle end (analysis)",
         float(Mw[-1]), 10.068)
else:
    print(f"  SKIPPED: {TN2711_CSV} missing")

# ----------------------------------------------------------------- (e)
print("\n== (e) BL integral method vs Sivells/CONTUR (Mach 4, cooled wall) ==")
if CONTUR_CSV.exists():
    from nozzlemoc.bl import FlowConditions, solve_bl
    recs = read_ext_csv(CONTUR_CSV)
    x_in = np.array([float(r["x_in"]) for r in recs])
    r_in = np.array([float(r["r_inviscid_in"]) for r in recs])
    Mw_ = np.array([float(r["mach_wall"]) for r in recs])
    k0 = int(np.argmin(r_in))
    x = (x_in[k0:] - x_in[k0]) / CONTUR_YT_IN
    r = r_in[k0:] / CONTUR_YT_IN
    M = np.maximum(Mw_[k0:], 1.0 + 1e-6)
    thw = np.arctan2(np.gradient(r), np.gradient(x))
    s = np.concatenate([[0.0],
                        np.cumsum(np.hypot(np.diff(x), np.diff(r)))])
    # CONTUR run conditions: p0=200 psi, T0=1638 R, Tw=540 R (cooled),
    # exit values printed by CONTUR: theta=0.1562 in, delta*=0.3380 in,
    # H=2.163 (its variable-N power-law method).
    cond = FlowConditions(p0=200 * 6894.76, T0=1638 / 1.8,
                          r_t=CONTUR_YT_IN * 0.0254, Tw=540 / 1.8)
    bl = solve_bl(gas, cond, s, x, r, M, thw)
    note("contur_bl_m4", "exit theta_mom [in]",
         float(bl.theta_mom[-1] * CONTUR_YT_IN), 0.1562)
    note("contur_bl_m4", "exit delta* [in]",
         float(bl.delta_star[-1] * CONTUR_YT_IN), 0.3380)
    note("contur_bl_m4", "exit shape factor H", float(bl.H[-1]), 2.163)
    print("  (theta agrees to ~26%; the delta* gap is the cooled-wall "
        "shape-factor closure:\n   1/7-power Crocco-Busemann H=4.6 vs "
        "Sivells variable-N H=2.16 at Tw/Taw~0.36.\n   Adiabatic our "
        "H(M=4)=7.66 is the canonical flat-plate value. Paper: quote "
        "the BL\n   correction with a method band under strong cooling; "
        "see known-limitations.)")
else:
    print(f"  SKIPPED: {CONTUR_CSV} missing")

OUT.parent.mkdir(exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\nwrote {OUT} ({len(rows)} rows)")
