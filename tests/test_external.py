"""External-validation anchors (slow; RESEARCH_GUIDE.md section 3).

Run with:  pytest -m slow tests/test_external.py

Tests whose external input CSVs (under external/results/, gitignored) are
absent skip themselves; regenerate the inputs per the comments in
scripts/10_external_validation.py.
"""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_ideal, march_direct
from nozzlemoc.planar_mln import design_planar_mln

EXT = Path(__file__).parents[1] / "external" / "results"
CONTUR_CSV = EXT / "contur_mach4_axisymmetric.csv"
XDMOC_CSV = EXT / "nozzlemocsup_planar_mln_M2.4_n100_tanslope_fix.csv"
TN2711_CSV = Path(__file__).parent / "data" / "naca_tn2711_tableV_phi0.csv"
CONTUR_YT_IN = 3.7417

pytestmark = pytest.mark.slow


def _read(path):
    lines = [l for l in open(path) if not l.startswith("#")]
    return list(csv.DictReader(lines))


def test_ut_austin_tic_geometry():
    """arXiv:1906.08500 sec 2.1 NASA-MSFC TIC: a parent Md=6.5 ideal contour
    with the solved centerline length reproduces (r_e/r_t, L/r_t); the
    non-fitted wall Mach at the cut must sit in the physical 4.7-5.3 band."""
    gas = Gas(1.4)
    re_t, L_t = 117.43 / 19.0, 350.52 / 19.0
    d = design_ideal(gas, 6.5, x_uniform=10.022, n_axis=400)
    x, r = d.wall_x, d.wall_r
    assert r[-1] > re_t, "parent contour never reaches the UT exit radius"
    k = int(np.searchsorted(r, re_t))
    f = (re_t - r[k - 1]) / (r[k] - r[k - 1])
    xc = x[k - 1] + f * (x[k] - x[k - 1])
    Mw = float(d.wall_M[k - 1] + f * (d.wall_M[k] - d.wall_M[k - 1]))
    assert xc == pytest.approx(L_t, rel=0.01)
    assert 4.7 < Mw < 5.3


@pytest.mark.skipif(not CONTUR_CSV.exists(), reason="CONTUR output missing")
def test_contur_m4_wall_mach_analysis():
    """Direct-MOC analysis of CONTUR's inviscid Mach-4 contour must
    reproduce CONTUR's wall Mach: RMS < 0.5%, max < 1%, exit within 1%."""
    from scipy.interpolate import PchipInterpolator
    gas = Gas(1.4)
    recs = _read(CONTUR_CSV)
    x_in = np.array([float(r["x_in"]) for r in recs])
    r_in = np.array([float(r["r_inviscid_in"]) for r in recs])
    Mw_c = np.array([float(r["mach_wall"]) for r in recs])
    k0 = int(np.argmin(r_in))
    xc = (x_in - x_in[k0]) / CONTUR_YT_IN
    rc = r_in / CONTUR_YT_IN
    pch = PchipInterpolator(xc, rc)
    dpch = pch.derivative()
    res = march_direct(gas, lambda x: (float(pch(x)), float(dpch(x))),
                       x_end=float(xc[-1]) - 0.05, Rc=6.0, n_line=61)
    xw, _, Mw_o, _ = res.wall_arrays()
    mask = (xc > 1.0) & (xc < xw[-1])
    M_ours = np.interp(xc[mask], xw, Mw_o)
    dev = (M_ours - Mw_c[mask]) / Mw_c[mask]
    assert float(np.sqrt(np.mean(dev ** 2))) < 5e-3
    assert float(np.max(np.abs(dev))) < 1e-2
    assert M_ours[-1] == pytest.approx(Mw_c[mask][-1], rel=1e-2)


@pytest.mark.skipif(not CONTUR_CSV.exists(), reason="CONTUR output missing")
def test_contur_m4_design_exit_radius():
    """Design-side endpoint: our ideal Mach-4 contour's exit radius must
    match CONTUR's (wall shapes are non-unique, endpoints are not)."""
    gas = Gas(1.4)
    recs = _read(CONTUR_CSV)
    r_in = np.array([float(r["r_inviscid_in"]) for r in recs])
    d = design_ideal(gas, 4.0, Rc=6.0, x_uniform=26.0, n_axis=600)
    assert float(d.wall_r[-1]) == pytest.approx(
        float(r_in[-1]) / CONTUR_YT_IN, rel=2e-3)


@pytest.mark.skipif(not TN2711_CSV.exists(), reason="TN-2711 CSV missing")
def test_naca_tn2711_mach10_analysis():
    """NACA TN-2711 Mach-10 nozzle (Table V, phi=0, inviscid, gamma=1.4):
    exit radius must match quasi-1D at M=10.068 to 0.1%, and marching our
    direct MOC through the tabulated wall must recover the design Mach."""
    from scipy.interpolate import PchipInterpolator
    gas = Gas(1.4)
    recs = _read(TN2711_CSV)
    x = np.array([float(r["x_rcr"]) for r in recs])
    R = np.array([float(r["R_rcr"]) for r in recs])
    k0 = int(np.argmin(R))
    rt = R[k0]
    assert float(R[-1] / rt) == pytest.approx(
        math.sqrt(float(gas.area_ratio(10.068))), rel=1e-3)
    xs = (x[k0:] - x[k0]) / rt
    rs = R[k0:] / rt
    xa = (x[k0 - 1:k0 + 2] - x[k0]) / rt
    Rc = 1.0 / (2 * np.polyfit(xa, R[k0 - 1:k0 + 2] / rt, 2)[0])
    pch = PchipInterpolator(xs, rs)
    dp = pch.derivative()
    res = march_direct(gas, lambda t: (float(pch(t)), float(dp(t))),
                       x_end=float(xs[-1]) - 1.0, Rc=Rc, n_line=41)
    xw, _, Mw, _ = res.wall_arrays()
    assert float(Mw[-1]) == pytest.approx(10.068, rel=5e-3)
    tail = Mw[xw > 355.0]          # straight section (x > ~70.5 r_cr)
    assert float(np.max(tail) - np.min(tail)) < 0.1


@pytest.mark.skipif(not CONTUR_CSV.exists(), reason="CONTUR output missing")
def test_contur_bl_comparison_bands():
    """BL vs Sivells/CONTUR at Mach 4, strongly cooled wall (Tw/Taw~0.36).
    CONTUR exit values: theta=0.1562 in, delta*=0.3380 in, H=2.163. Our
    1/7-power Crocco-Busemann closure differs under strong cooling (a
    documented limitation); these bands pin the CURRENT relationship so
    silent drift is caught, not to assert equality."""
    from nozzlemoc.bl import FlowConditions, solve_bl
    gas = Gas(1.4)
    recs = _read(CONTUR_CSV)
    x_in = np.array([float(r["x_in"]) for r in recs])
    r_in = np.array([float(r["r_inviscid_in"]) for r in recs])
    Mw = np.array([float(r["mach_wall"]) for r in recs])
    k0 = int(np.argmin(r_in))
    x = (x_in[k0:] - x_in[k0]) / CONTUR_YT_IN
    r = r_in[k0:] / CONTUR_YT_IN
    M = np.maximum(Mw[k0:], 1.0 + 1e-6)
    thw = np.arctan2(np.gradient(r), np.gradient(x))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(r)))])
    cond = FlowConditions(p0=200 * 6894.76, T0=1638 / 1.8,
                          r_t=CONTUR_YT_IN * 0.0254, Tw=540 / 1.8)
    bl = solve_bl(gas, cond, s, x, r, M, thw)
    assert 0.60 < float(bl.theta_mom[-1] * CONTUR_YT_IN) / 0.1562 < 0.95
    assert 1.40 < float(bl.delta_star[-1] * CONTUR_YT_IN) / 0.3380 < 1.80


@pytest.mark.skipif(not XDMOC_CSV.exists(), reason="cross-code CSV missing")
def test_crosscode_planar_mln_exit_height():
    """Nozzle_MOC_supersonic (tan-slope-corrected, n=100) and ours must
    agree on the Me=2.4 planar MLN exit height, and both with A/A*."""
    gas = Gas(1.4)
    y_ext = max(float(r["y"]) for r in _read(XDMOC_CSV))
    ours = design_planar_mln(2.4, n=100).exit_height
    ar = float(gas.area_ratio(2.4))
    assert ours == pytest.approx(y_ext, rel=5e-3)
    assert y_ext == pytest.approx(ar, rel=2e-3)
