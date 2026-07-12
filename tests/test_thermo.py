import math

import numpy as np
import pytest

from nozzlemoc.thermo import Gas


def test_prandtl_meyer_table_values():
    gas = Gas(1.4)
    # canonical table values (Anderson App. C), degrees
    assert math.degrees(gas.prandtl_meyer(2.0)) == pytest.approx(26.38, abs=0.01)
    assert math.degrees(gas.prandtl_meyer(3.0)) == pytest.approx(49.76, abs=0.01)
    # brief: nu(inf) = 130.454 deg for gamma = 1.4
    assert math.degrees(gas.nu_max) == pytest.approx(130.454, abs=0.01)


def test_half_turning_angles_match_brief():
    gas = Gas(1.4)
    assert 0.5 * math.degrees(gas.prandtl_meyer(2.4)) == pytest.approx(18.37, abs=0.02)
    assert 0.5 * math.degrees(gas.prandtl_meyer(3.0)) == pytest.approx(24.88, abs=0.02)


def test_inverse_prandtl_meyer_roundtrip():
    gas = Gas(1.4)
    M = np.linspace(1.001, 12.0, 400)
    nu = gas.prandtl_meyer(M)
    M2 = gas.inv_prandtl_meyer(nu)
    assert np.max(np.abs(M2 - M)) < 1e-9


def test_mach_from_area_ratio_matches_jte0419_case():
    # A_e/A* = 3.0 must give M_e = 2.6374 (quasi-1D, gamma = 1.4)
    gas = Gas(1.4)
    Me = gas.mach_from_area_ratio(3.0)
    assert Me == pytest.approx(2.6374, abs=5e-4)
    assert float(gas.area_ratio(Me)) == pytest.approx(3.0, abs=1e-9)


def test_mach_angle():
    gas = Gas(1.4)
    assert math.degrees(float(gas.mach_angle(2.0))) == pytest.approx(30.0, abs=1e-10)


def test_velocity_mach_consistency():
    gas = Gas(1.4)
    M = np.linspace(1.01, 6.0, 50)
    V = gas.V_from_M(M)
    assert np.max(np.abs(gas.M_from_uv(V, 0.0) - M)) < 1e-12


def test_isentropic_ratios():
    gas = Gas(1.4)
    assert float(gas.p_ratio(1.0)) == pytest.approx(0.5283, abs=1e-4)
    assert float(gas.T_ratio(2.0)) == pytest.approx(0.5556, abs=1e-4)
    assert gas.p0_bar == pytest.approx((1.4 + 1) / 2.8)


def test_cf_vacuum_monotone():
    gas = Gas(1.4)
    cfs = [gas.cf_vacuum_1d(Me) for Me in (2.0, 2.5, 3.0, 4.0, 5.0)]
    assert all(b > a for a, b in zip(cfs, cfs[1:]))
    assert 1.2 < cfs[0] < 2.1 and cfs[-1] < 2.1
