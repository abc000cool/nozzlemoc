"""Verification of the characteristic unit processes against EXACT solutions:

* axisymmetric point-source flow:  A/A* = (R/R*)^2  (delta = 1)
* planar line-source flow:         A/A* =  R/R*     (delta = 0)

Radial source flow is an exact solution of the full potential equations, so
marching an initial-value line downstream must reproduce M(R) and the radial
flow direction at every computed mesh point. This exercises interior_point,
axis_point (including the v/r -> dv/dr axis limit), and the source term.
"""

import math

import numpy as np
import pytest

from nozzlemoc.thermo import Gas
from nozzlemoc.unit_process import (FlowPoint, axis_point, interior_point,
                                    inverse_interior_point)


def source_point(gas: Gas, x: float, r: float, dim: int) -> FlowPoint:
    """Exact source-flow state at (x, r) with sonic radius R* = 1."""
    R = math.hypot(x, r)
    ar = R ** 2 if dim == 2 else R
    M = gas.mach_from_area_ratio(ar)
    V = float(gas.V_from_M(M))
    return FlowPoint(x, r, V * x / R, V * r / R)


def _source_march(gas: Gas, npts: int, x_end: float = 3.2):
    """march_direct through a conical wall that is an exact source-flow
    streamline (cone through the origin), seeded with the exact IVL."""
    from nozzlemoc.axisym import march_direct
    x0 = 2.0
    tan_w = math.tan(math.radians(30.0))
    rr = np.linspace(0.0, x0 * tan_w, npts)
    ivl = [source_point(gas, x0, float(r), 2) for r in rr]
    ivl[0] = FlowPoint(x0, 0.0, ivl[0].u, 0.0)

    def wall(x):
        return (x * tan_w, tan_w)

    return march_direct(gas, wall, x_end=x_end, ivl=ivl)


def test_source_flow_march_direct():
    gas = Gas(1.4)
    res = _source_march(gas, 41)
    assert res.mdot_err_rel < 5e-3
    errM, errTh = [], []
    for ln in res.lines[::5]:
        for p in ln:
            R = math.hypot(p.x, p.r)
            M_exact = gas.mach_from_area_ratio(R ** 2)
            errM.append(abs(p.M(gas) - M_exact) / M_exact)
            if p.r > 1e-9:
                errTh.append(abs(p.theta - math.atan2(p.r, p.x)))
    assert max(errM) < 5e-3, f"max Mach error {max(errM):.2e}"
    assert max(errTh) < 5e-3, f"max angle error {max(errTh):.2e}"


def test_source_flow_march_converges():
    """Error decreases when the radial grid is refined."""
    gas = Gas(1.4)

    def run(npts):
        res = _source_march(gas, npts, x_end=2.8)
        errs = []
        for p in res.lines[-1]:
            R = math.hypot(p.x, p.r)
            errs.append(abs(p.M(gas) - gas.mach_from_area_ratio(R ** 2)))
        return max(errs)

    e_coarse, e_fine = run(21), run(42)
    assert e_fine < 0.6 * e_coarse


def test_inverse_interior_point_source_flow():
    """Inverse (outward) marching reproduces source flow from axis data."""
    gas = Gas(1.4)
    xs = np.linspace(2.0, 3.0, 41)
    row = [source_point(gas, float(x), 0.0, 2) for x in xs]
    for p in row:
        assert p.v == pytest.approx(0.0)
    for _ in range(15):
        new = []
        for k in range(len(row) - 1):
            new.append(inverse_interior_point(gas, row[k], row[k + 1], delta=1))
        row = new
    errs = []
    for p in row:
        R = math.hypot(p.x, p.r)
        M_exact = gas.mach_from_area_ratio(R ** 2)
        errs.append(abs(p.M(gas) - M_exact) / M_exact)
        errs.append(abs(p.theta - math.atan2(p.r, p.x)))
    assert max(errs) < 5e-3, f"inverse-march max error {max(errs):.2e}"


def test_planar_interior_preserves_invariants():
    """delta=0 interior process keeps K+- constant to discretization order,
    with third-order (one-step) error decay under refinement."""
    gas = Gas(1.4)

    def K(p, sign):
        return p.theta + sign * float(gas.prandtl_meyer(p.M(gas)))

    errs = []
    for h in (0.2, 0.1, 0.05):
        p1 = source_point(gas, 2.00, 0.20 + h, 1)
        p2 = source_point(gas, 2.00 + 0.1 * h, 0.20 - h, 1)
        p4 = interior_point(gas, p1, p2, delta=0)
        errs.append(max(abs(K(p4, +1) - K(p1, +1)),
                        abs(K(p4, -1) - K(p2, -1))))
    assert errs[-1] < 5e-6
    assert errs[2] < 0.25 * errs[1] < 0.25 * 0.25 * errs[0]
