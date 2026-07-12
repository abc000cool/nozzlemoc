"""Axisymmetric designer/analyzer integration tests.

Physics checks:
* sharp-corner MLN hits the target exit Mach after the theta_max iteration,
  and the converged theta_max DIFFERS from the planar half-turning value
  (the paper's central point);
* mass flow across the terminal characteristic equals the choked value;
* the Sivells-type ideal contour reproduces the quasi-1D exit radius and a
  near-uniform exit;
* direct march over a conical wall conserves mass flow.
"""

import math

import numpy as np
import pytest

from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_ideal, design_mln_sharp, march_direct
from nozzlemoc.contours import conical_contour
from nozzlemoc.performance import mass_flow_axisym, mdot_star_axisym


@pytest.fixture(scope="module")
def mln24():
    return design_mln_sharp(Gas(1.4), 2.4, n=40)


@pytest.fixture(scope="module")
def ideal25():
    return design_ideal(Gas(1.4), 2.5, n_axis=240)


def test_mln_hits_target_mach(mln24):
    assert mln24.Me_achieved == pytest.approx(2.4, abs=1e-6)


def test_mln_theta_max_differs_from_planar(mln24):
    d = math.degrees(abs(mln24.theta_max - mln24.theta_max_planar))
    assert d > 0.3, "axisymmetric theta_max should differ from nu(Me)/2"


def test_mln_exit_flow_quality(mln24):
    # the axisymmetric cancellation wall cannot produce a perfectly uniform
    # exit (source term); the residual nonuniformity is a reported result
    assert mln24.exit_metrics["M_rel_rms"] < 0.05
    assert mln24.exit_metrics["theta_max_abs"] < 0.08


def test_mln_mass_conservation(mln24):
    gas = Gas(1.4)
    md = mass_flow_axisym(gas, mln24.lines[-1])
    assert md == pytest.approx(mdot_star_axisym(gas), rel=0.02)


def test_mln_cf_close_to_1d(mln24):
    # nonuniform-exit/divergence losses make C_F fall slightly below 1D
    gas = Gas(1.4)
    cf1d = gas.cf_vacuum_1d(2.4)
    assert mln24.cf_vacuum == pytest.approx(cf1d, rel=0.05)
    assert mln24.cf_vacuum < cf1d * 1.005


def test_mln_geometry(mln24):
    assert np.all(np.diff(mln24.wall_x) > 0)
    assert mln24.exit_radius > 1.0
    # exit radius should approximate the quasi-1D value
    r1d = math.sqrt(float(Gas(1.4).area_ratio(2.4)))
    assert mln24.exit_radius == pytest.approx(r1d, rel=0.05)


def test_ideal_exit_radius(ideal25):
    r1d = math.sqrt(float(Gas(1.4).area_ratio(2.5)))
    assert ideal25.exit_radius == pytest.approx(r1d, rel=0.02)


def test_ideal_exit_uniformity(ideal25):
    assert ideal25.exit_metrics["M_rel_rms"] < 8e-3
    assert abs(ideal25.exit_metrics["M_mean"] - 2.5) < 0.02


def test_ideal_wall_slope_consistency(ideal25):
    # flow angle vs numerical contour slope (mass-flow wall is a streamline)
    assert ideal25.slope_consistency < 0.03


def test_ideal_cf_close_to_1d(ideal25):
    gas = Gas(1.4)
    assert ideal25.cf_vacuum == pytest.approx(gas.cf_vacuum_1d(2.5), rel=0.02)


def test_ideal_truncation_monotone(ideal25):
    cf = ideal25.cf_truncation
    assert np.all(np.diff(cf) > -1e-6)      # C_F grows along the wall
    x, r, cf_t, Mw = ideal25.truncate(0.6)
    assert cf_t < ideal25.cf_vacuum
    assert x[-1] < ideal25.length


def test_march_direct_conical_mass_conservation():
    gas = Gas(1.4)
    cone = conical_contour(eps=6.0, half_angle_deg=15.0, Rc=2.0)
    res = march_direct(gas, cone.wall_fn(), x_end=float(cone.x[-1]) * 0.98,
                       Rc=2.0, n_line=31)
    assert res.mdot_err_rel < 0.01
    x, r, M, th = res.wall_arrays()
    assert np.all(np.diff(M) > -1e-6)        # wall Mach increases in a cone
