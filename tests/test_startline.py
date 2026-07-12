import math

import numpy as np
import pytest

from nozzlemoc.thermo import Gas
from nozzlemoc.startline import (sauer_alpha, sauer_uv, sauer_throat_shift,
                                 sauer_ivl)


def test_sauer_satisfies_transonic_pde():
    """Sauer's solution satisfies (gamma+1) ub ub_x = vb_r + vb/r and
    irrotationality ub_r = vb_x identically (checked by central FD)."""
    gas = Gas(1.4)
    alpha = sauer_alpha(gas, 2.0)
    h = 1e-6
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.uniform(-0.1, 0.3)
        r = rng.uniform(0.05, 1.0)
        u, v = sauer_uv(gas, alpha, x, r)
        ub = u - 1.0
        ub_x = (sauer_uv(gas, alpha, x + h, r)[0]
                - sauer_uv(gas, alpha, x - h, r)[0]) / (2 * h)
        ub_r = (sauer_uv(gas, alpha, x, r + h)[0]
                - sauer_uv(gas, alpha, x, r - h)[0]) / (2 * h)
        vb_x = (sauer_uv(gas, alpha, x + h, r)[1]
                - sauer_uv(gas, alpha, x - h, r)[1]) / (2 * h)
        vb_r = (sauer_uv(gas, alpha, x, r + h)[1]
                - sauer_uv(gas, alpha, x, r - h)[1]) / (2 * h)
        cont = gas.gp1 * ub * ub_x - (vb_r + v / r)
        irrot = ub_r - vb_x
        assert abs(cont) < 5e-6
        assert abs(irrot) < 5e-6


def test_sauer_wall_curvature_condition():
    """d(vb)/dx at the throat wall equals 1/Rc (definition of alpha)."""
    gas = Gas(1.4)
    for Rc in (1.0, 2.0, 5.0):
        alpha = sauer_alpha(gas, Rc)
        x_th = sauer_throat_shift(gas, alpha)
        h = 1e-6
        dv_dx = (sauer_uv(gas, alpha, x_th + h, 1.0)[1]
                 - sauer_uv(gas, alpha, x_th - h, 1.0)[1]) / (2 * h)
        assert dv_dx == pytest.approx(1.0 / Rc, rel=1e-6)


def test_sauer_ivl_properties():
    gas = Gas(1.4)
    pts, x_ivl, r_wall = sauer_ivl(gas, Rc=2.0, n=31, M_axis=1.15)
    assert x_ivl > 0.0
    assert pts[0].r == 0.0 and pts[0].v == 0.0
    M = [p.M(gas) for p in pts]
    assert all(m > 1.0 for m in M)
    assert M[0] == pytest.approx(1.15, abs=0.02)
    # M increases from axis to wall on the Sauer line
    assert M[-1] > M[0]
    assert pts[-1].r == pytest.approx(r_wall)
