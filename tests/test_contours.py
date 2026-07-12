import math

import numpy as np
import pytest

from nozzlemoc.contours import (conical_contour, rao_optimum_moc,
                                rao_top_angles, rao_top_contour)


def test_rao_top_geometry():
    eps = 10.0
    bell = rao_top_contour(eps, frac=0.8)
    assert bell.r[0] == pytest.approx(1.0)
    assert bell.r[-1] == pytest.approx(math.sqrt(eps), rel=1e-9)
    L_expected = 0.8 * (math.sqrt(eps) - 1.0) / math.tan(math.radians(15.0))
    assert bell.x[-1] == pytest.approx(L_expected, rel=1e-9)
    assert np.all(np.diff(bell.x) > 0)
    assert np.all(np.diff(bell.r) > 0)


def test_rao_top_slope_continuity():
    bell = rao_top_contour(10.0, frac=0.8)
    slope = np.gradient(bell.r, bell.x)
    # slope near the arc/parabola junction stays close to tan(theta_n)
    k = np.argmin(np.abs(bell.x - 0.382 * math.sin(bell.theta_n)))
    assert slope[k] == pytest.approx(math.tan(bell.theta_n), rel=0.08)
    # exit slope approaches tan(theta_e)
    assert slope[-1] == pytest.approx(math.tan(bell.theta_e), rel=0.10)


def test_rao_angles_trends():
    tn10, te10 = rao_top_angles(10.0, 0.8)
    tn40, te40 = rao_top_angles(40.0, 0.8)
    assert tn40 > tn10          # bigger area ratio -> larger initial angle
    assert te40 < te10          # ... and smaller exit angle
    tn10_60, te10_60 = rao_top_angles(10.0, 0.6)
    assert tn10_60 > tn10       # shorter bell -> more aggressive angles
    assert te10_60 > te10


def test_conical():
    cone = conical_contour(6.0, 15.0)
    assert cone.r[-1] == pytest.approx(math.sqrt(6.0), rel=1e-9)
    slope = np.gradient(cone.r, cone.x)
    assert slope[-1] == pytest.approx(math.tan(math.radians(15.0)), rel=0.02)


def test_full_rao_scaffold_raises():
    with pytest.raises(NotImplementedError):
        rao_optimum_moc()
