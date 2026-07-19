"""SU2 cross-verification of the MOC solutions (weeks 12-13; slow).

Requires the SU2 surface outputs (gitignored) under cfd_cases/*/ --
regenerate with tools/SU2 per RESEARCH_GUIDE.md section 6. Reference
values were produced with SU2 v8.5.0 (JST, MUSCL off) and reproduce the
original build-session numbers to the printed digit.

Bands assert the CURRENT relationship to catch silent drift; the
physical targets are wall-p RMS < 2% on the fine mesh (sharp-corner MLN,
discretization-limited, observed order ~1.4) and ~1% plateau for the
smooth-wall TIC/TOP cases (reference-limited).
"""

from pathlib import Path

import pandas as pd
import pytest

from nozzlemoc.cfd.post import compare_wall_pressure, read_su2_surface_csv

ROOT = Path(__file__).parents[1]
P0 = 1.0e6
X_SKIP = 0.6


def _rms(case, tag):
    d = ROOT / "cfd_cases" / case
    f = d / f"surface_flow_{tag}.csv"
    if not f.exists():
        pytest.skip(f"{f} missing -- run SU2 first (RESEARCH_GUIDE sec. 6)")
    moc = pd.read_csv(d / "moc_wall.csv")
    moc = moc[moc["x"] > moc["x"].min() + X_SKIP]
    su2 = read_su2_surface_csv(f)
    return compare_wall_pressure(moc["x"], moc["p_over_p0"], su2,
                                 p0=P0)["rel_rms"]


@pytest.mark.slow
def test_mln_me24_monotone_and_in_target():
    c, m, f = (_rms("mln_me24", t) for t in "cmf")
    assert c > m > f                     # monotone convergence
    assert f < 0.02                      # fine mesh inside the <2% target
    assert c == pytest.approx(0.0284, abs=0.002)   # build-session anchor


@pytest.mark.slow
def test_tic70_me30_reference_limited_plateau():
    vals = [_rms("tic70_me30", t) for t in "cmf"]
    assert all(v < 0.015 for v in vals)  # ~1% plateau, inside target
    assert max(vals) - min(vals) < 0.005  # plateau, not divergence


@pytest.mark.slow
def test_top80_me30_plateau_after_inlet_fix():
    """Throat-plane uniform inlet (like the MLN). The startline-station
    inlet variants produced systematic 14-32% offsets -- see the comments
    in 08_cfd_setup.py; this band pins the corrected setup."""
    vals = [_rms("top80_me30", t) for t in "cmf"]
    assert all(0.015 < v < 0.035 for v in vals)   # ~2.5% plateau
    assert max(vals) - min(vals) < 0.008          # plateau, not divergence
