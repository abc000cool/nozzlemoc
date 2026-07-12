"""Planar MLN validation against the Anderson Ch. 11 benchmarks:

* theta_max = nu(Me)/2 (half-turning theorem)
* exit-to-throat height ratio equals A_e/A* (2.4030 at Me = 2.4)
* inputting the A/A* = 3 case recovers Me = 2.6374 exit flow
"""

import math

import numpy as np
import pytest

from nozzlemoc.thermo import Gas
from nozzlemoc.planar_mln import design_planar_mln


def test_theta_max_is_half_nu():
    res = design_planar_mln(2.4, n=40)
    assert math.degrees(res.theta_max) == pytest.approx(18.375, abs=0.01)


def test_exit_height_matches_area_ratio_M24():
    gas = Gas(1.4)
    res = design_planar_mln(2.4, n=200)
    ar = float(gas.area_ratio(2.4))
    assert ar == pytest.approx(2.4031, abs=2e-4)      # Anderson: 2.403
    assert res.exit_height == pytest.approx(ar, abs=0.01)


def test_area_ratio_3_case():
    gas = Gas(1.4)
    Me = gas.mach_from_area_ratio(3.0)
    res = design_planar_mln(Me, n=200)
    assert res.exit_height == pytest.approx(3.0, abs=0.012)


def test_terminal_line_is_uniform_Me():
    gas = Gas(1.4)
    res = design_planar_mln(2.4, n=60)
    last = res.lines[-1]
    for nd in last:
        assert nd.M == pytest.approx(2.4, abs=1e-9)
        assert nd.theta == pytest.approx(0.0, abs=1e-12)


def test_wall_monotonicity():
    res = design_planar_mln(3.0, n=80)
    assert np.all(np.diff(res.wall_x) > 0)
    assert np.all(np.diff(res.wall_y) > 0)
    wt = res.wall_theta
    assert np.all(np.diff(wt) < 1e-12)
    assert wt[-1] == pytest.approx(0.0, abs=1e-9)


def test_exit_height_convergence():
    gas = Gas(1.4)
    ar = float(gas.area_ratio(2.4))
    errs = [abs(design_planar_mln(2.4, n=n).exit_height - ar)
            for n in (25, 50, 100)]
    assert errs[2] < errs[0]
