"""Transonic startline (initial-value line) generators.

Sauer's 1947 small-perturbation solution about the sonic state (NACA TM-1147)
for a smooth throat of wall radius of curvature R_c (in units of r_t):

    u/a* = 1 + ub,   v/a* = vb
    ub(x, r) = alpha x + (gamma+1)/4 alpha^2 r^2
    vb(x, r) = (gamma+1)/2 alpha^2 x r + (gamma+1)^2/16 alpha^3 r^3
    alpha    = sqrt(2 / ((gamma+1) R_c))          [axisymmetric, r_t = 1]

with x measured from the sonic point on the axis. The geometric throat (wall
minimum) sits at x_th = -(gamma+1) alpha / 8. The solution satisfies the
transonic small-disturbance equation (gamma+1) ub ub_x = vb_r + vb/r and
irrotationality ub_r = vb_x exactly (verified in tests/test_startline.py).

Planar variant: alpha_pl = sqrt(1 / ((gamma+1) R_c)) with
    ub = alpha x + (gamma+1)/2 alpha^2 y^2 ... (delta=0 form); only the
axisymmetric form is used by the designers in this package.

Hall's (1962) higher-order transonic solution is a documented extension point
(see docs/DERIVATIONS.md); Sauer is sufficient for R_c >~ 1.
"""

from __future__ import annotations

import math

import numpy as np

from .thermo import Gas
from .unit_process import FlowPoint

__all__ = ["sauer_alpha", "sauer_uv", "sauer_throat_shift", "sauer_ivl"]


def sauer_alpha(gas: Gas, Rc: float) -> float:
    """Sauer expansion parameter alpha for axisymmetric flow (r_t = 1)."""
    if Rc <= 0.0:
        raise ValueError("throat radius of curvature must be positive")
    return math.sqrt(2.0 / (gas.gp1 * Rc))


def sauer_uv(gas: Gas, alpha: float, x, r):
    """Perturbation velocities (u/a*, v/a*) at (x, r); x from the axis sonic point."""
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    gp1 = gas.gp1
    ub = alpha * x + 0.25 * gp1 * alpha ** 2 * r ** 2
    vb = 0.5 * gp1 * alpha ** 2 * x * r + gp1 ** 2 * alpha ** 3 * r ** 3 / 16.0
    return 1.0 + ub, vb


def sauer_throat_shift(gas: Gas, alpha: float) -> float:
    """x-location of the geometric throat (wall minimum) relative to the
    sonic point on the axis: x_th = -(gamma+1) alpha r_t^2 / 8."""
    return -gas.gp1 * alpha / 8.0


def sauer_ivl(gas: Gas, Rc: float = 2.0, n: int = 41, M_axis: float = 1.15):
    """Initial-value line for the direct (analysis) axisymmetric march.

    A straight vertical line at the x-station where the axis Mach number
    equals ``M_axis`` (Sauer estimate), spanning the axis to the wall.
    Returns (points, x_ivl, r_wall_at_ivl) with x in the NOZZLE frame
    (x = 0 at the geometric throat).

    The wall near the throat is the circular arc r_w = 1 + Rc - sqrt(Rc^2 - x^2).
    """
    alpha = sauer_alpha(gas, Rc)
    x_th = sauer_throat_shift(gas, alpha)
    # target axis perturbation for M ~ M_axis:  M ~= 1 + (gamma+1)/2 ub
    ub_target = 2.0 * (M_axis - 1.0) / gas.gp1
    x_sauer = ub_target / alpha           # in the Sauer (sonic-point) frame
    x_noz = x_sauer + (-x_th)             # nozzle frame: throat at x = 0
    if x_noz < 0.0:
        raise ValueError("IVL falls upstream of the throat; raise M_axis")
    r_wall = 1.0 + Rc - math.sqrt(max(Rc * Rc - x_noz * x_noz, 0.0))
    rr = np.linspace(0.0, r_wall, n)
    u, v = sauer_uv(gas, alpha, x_sauer, rr)
    pts = [FlowPoint(x_noz, float(ri), float(ui), float(vi))
           for ri, ui, vi in zip(rr, u, v)]
    # enforce exact axis symmetry on the first point
    pts[0] = FlowPoint(x_noz, 0.0, pts[0].u, 0.0)
    return pts, x_noz, r_wall


def sauer_axis_mach(gas: Gas, Rc: float, x_noz):
    """Axis Mach number vs nozzle-frame x from the Sauer solution
    (valid for small |x|; used to seed centerline prescriptions)."""
    alpha = sauer_alpha(gas, Rc)
    x_sauer = np.asarray(x_noz, dtype=float) + gas.gp1 * alpha / 8.0
    ub = alpha * x_sauer
    return 1.0 + 0.5 * gas.gp1 * ub
