"""Digit-level comparison against Anderson's hand-worked Ch. 11 table.

The fixture ``tests/data/anderson_table.csv`` holds the book's point-by-point
table for the Me = 2.4 planar MLN (7-characteristic fan). Until it is
transcribed from a library copy, these tests skip (RESEARCH_GUIDE.md sec. 2).

Two checks:

1. Row self-consistency through our thermo relations: theta = (K- + K+)/2,
   nu = (K- - K+)/2, M = inv_prandtl_meyer(nu), mu = asin(1/M), each matched
   to the table's printed precision.
2. Mesh-state coverage: every table (K-, K+) state appears among the node
   states of ``design_planar_mln(2.4, n=7)`` run with Anderson's fan angles
   (states are exact Riemann-invariant algebra in planar flow, so this is a
   digit-level statement, independent of node positions).
"""

import csv
import math
from pathlib import Path

import pytest

from nozzlemoc.thermo import Gas
from nozzlemoc.planar_mln import design_planar_mln

FIXTURE = Path(__file__).parent / "data" / "anderson_table.csv"

# Tolerances matched to the table's printed precision.
TOL_ANGLE_DEG = 0.01   # angles printed to 2 decimals -> half-ulp + rounding
TOL_MACH = 5e-3        # M printed to 2-3 decimals


def _load_table():
    if not FIXTURE.exists():
        pytest.skip("anderson_table.csv fixture missing")
    with open(FIXTURE, newline="") as f:
        rows = [r for r in csv.DictReader(l for l in f if not l.startswith("#"))]
    if not rows:
        pytest.skip("anderson_table.csv has no data rows yet "
                    "(transcribe Anderson Ch. 11; see RESEARCH_GUIDE.md sec. 2)")
    return [{k: float(v) for k, v in r.items()} for r in rows]


def test_rows_consistent_with_thermo():
    gas = Gas(1.4)
    for r in _load_table():
        pt = int(r["point"])
        theta = 0.5 * (r["K_minus_deg"] + r["K_plus_deg"])
        nu = 0.5 * (r["K_minus_deg"] - r["K_plus_deg"])
        assert theta == pytest.approx(r["theta_deg"], abs=TOL_ANGLE_DEG), pt
        assert nu == pytest.approx(r["nu_deg"], abs=TOL_ANGLE_DEG), pt
        M = float(gas.inv_prandtl_meyer(math.radians(r["nu_deg"])))
        assert M == pytest.approx(r["M"], abs=TOL_MACH), pt
        mu = math.degrees(math.asin(1.0 / r["M"]))
        assert mu == pytest.approx(r["mu_deg"], abs=TOL_ANGLE_DEG), pt


def test_design_states_cover_table():
    table = _load_table()
    # Anderson's fan: first characteristic at the table's smallest positive
    # theta, last at theta_max = nu(Me)/2.
    theta_min = min(r["theta_deg"] for r in table if r["theta_deg"] > 0)
    res = design_planar_mln(2.4, n=7, theta_min_deg=theta_min)
    states = {(round(math.degrees(nd.theta + nd.nu), 3),
               round(math.degrees(nd.theta - nd.nu), 3))
              for line in res.lines for nd in line}

    def matched(row):
        return any(abs(km - row["K_minus_deg"]) < TOL_ANGLE_DEG
                   and abs(kp - row["K_plus_deg"]) < TOL_ANGLE_DEG
                   for km, kp in states)

    missing = [int(r["point"]) for r in table if not matched(r)]
    assert not missing, f"table points absent from mesh states: {missing}"
