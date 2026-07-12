import math

import numpy as np
import pytest

from nozzlemoc.thermo import Gas
from nozzlemoc.bl import (FlowConditions, cf_van_driest_ii, shape_factor,
                          solve_bl, bl_correct_design)


def test_shape_factor_incompressible_limit():
    # 1/7-power profile: H -> 9/7 = 1.2857 as Me -> 0
    gas = Gas(1.4)
    H = shape_factor(gas, 1e-4)
    assert H == pytest.approx(9.0 / 7.0, abs=2e-3)


def test_shape_factor_grows_with_mach():
    gas = Gas(1.4)
    H = shape_factor(gas, np.array([0.1, 1.0, 2.0, 3.0, 4.0]))
    assert np.all(np.diff(H) > 0)
    assert H[-1] > 4.0        # adiabatic turbulent H is large at M=4


def test_vd2_incompressible_limit_is_karman_schoenherr():
    gas = Gas(1.4)
    cf = float(cf_van_driest_ii(gas, 1.0e4, 1e-6, 300.0))
    lg = math.log10(1.0e4)
    cf_ks = 1.0 / (17.08 * lg ** 2 + 25.11 * lg + 6.012)
    assert cf == pytest.approx(cf_ks, rel=1e-3)


def test_vd2_compressibility_reduces_cf():
    gas = Gas(1.4)
    cfs = [float(cf_van_driest_ii(gas, 1e4, M, 300.0)) for M in (0.01, 2.0, 4.0)]
    assert cfs[0] > cfs[1] > cfs[2]


def test_flat_plate_growth():
    """Constant edge conditions: theta ~ s^(~0.8-0.9) (turbulent growth)."""
    gas = Gas(1.4)
    cond = FlowConditions(p0=1.0e6, T0=300.0, r_t=0.02)
    s = np.linspace(0.0, 50.0, 300)
    ones = np.ones_like(s)
    res = solve_bl(gas, cond, s, s, ones, 2.0 * ones, 0.0 * ones)
    th = res.theta_mom
    assert np.all(np.diff(th) > 0)
    # fit growth exponent on the second half (initial-condition-free)
    k = len(s) // 2
    p = np.polyfit(np.log(s[k:]), np.log(th[k:]), 1)[0]
    assert 0.65 < p < 0.95, f"growth exponent {p:.3f}"


def test_bl_correct_design_on_mln():
    from nozzlemoc.axisym import design_mln_sharp
    gas = Gas(1.4)
    mln = design_mln_sharp(gas, 2.4, n=30)
    cond = FlowConditions(p0=2.0e6, T0=300.0, r_t=0.02)
    out = bl_correct_design(gas, cond, mln.wall_points)
    ds = out["bl"].delta_star
    assert np.all(ds > 0)
    assert ds[-1] > ds[0]                     # BL grows downstream
    assert np.all(out["r_phys"] >= out["r_inviscid"])
    # displacement should be small but non-negligible (sub-percent of r_e)
    assert ds[-1] < 0.2
    assert out["bl"].dcf_thrust > 0
