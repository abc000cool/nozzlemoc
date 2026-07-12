"""Nozzle performance metrics from MOC flowfields.

Thrust and mass flow are evaluated as control-surface integrals over a
polyline of FlowPoints spanning the axis to the wall lip (any such surface is
valid by the momentum theorem; characteristic lines are used because the
marching schemes produce them natively, avoiding field interpolation):

    mdot = 2 pi INT r rho (u dr - v dx)
    F_x  = 2 pi INT r [ rho u (u dr - v dx) + (p - p_a) dr ]

in nondimensional units (rho by rho0, velocity by a*, length by r_t,
pressure by rho0 a*^2). The thrust coefficient is C_F = F_x / (p0_bar * pi)
since A* = pi r_t^2 (axisymmetric) with r_t = 1.

Planar variants (per unit depth, A* = 2 y_t) are provided for completeness.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .thermo import Gas
from .unit_process import FlowPoint

__all__ = [
    "mass_flow_axisym", "thrust_axisym", "cf_axisym",
    "segment_mass_flow", "segment_thrust",
    "exit_uniformity", "mdot_star_axisym",
]


def mdot_star_axisym(gas: Gas) -> float:
    """Ideal choked mass flow through the unit-radius throat, nondimensional:
    mdot* = rho* a* A* -> pi * (2/(gamma+1))^(1/(gamma-1))."""
    return math.pi * gas.rho_star


def _point_arrays(points: Sequence[FlowPoint]):
    x = np.array([p.x for p in points])
    r = np.array([p.r for p in points])
    u = np.array([p.u for p in points])
    v = np.array([p.v for p in points])
    return x, r, u, v


def segment_mass_flow(gas: Gas, pa: FlowPoint, pb: FlowPoint) -> float:
    """Trapezoidal mass flux through the surface of revolution swept by
    segment pa->pb (2 pi INT r rho (u dr - v dx))."""
    ra_u = pa.r * gas.rho_bar_from_V(pa.u, pa.v)
    rb_u = pb.r * gas.rho_bar_from_V(pb.u, pb.v)
    dr = pb.r - pa.r
    dx = pb.x - pa.x
    return math.pi * ((ra_u * pa.u + rb_u * pb.u) * dr
                      - (ra_u * pa.v + rb_u * pb.v) * dx)


def segment_thrust(gas: Gas, pa: FlowPoint, pb: FlowPoint,
                   p_amb: float = 0.0) -> float:
    """Trapezoidal x-momentum flux + pressure term through segment pa->pb:
    2 pi INT r [rho u (u dr - v dx) + (p - p_a) dr]."""
    rho_a = gas.rho_bar_from_V(pa.u, pa.v)
    rho_b = gas.rho_bar_from_V(pb.u, pb.v)
    p_a_ = gas.p0_bar * rho_a ** gas.gamma - p_amb
    p_b_ = gas.p0_bar * rho_b ** gas.gamma - p_amb
    dr = pb.r - pa.r
    dx = pb.x - pa.x
    fa = pa.r * rho_a * pa.u
    fb = pb.r * rho_b * pb.u
    ga = pa.r * rho_a * pa.v
    gb = pb.r * rho_b * pb.v
    mom = (fa * pa.u + fb * pb.u) * dr - (ga * pa.u + gb * pb.u) * dx
    pres = (pa.r * p_a_ + pb.r * p_b_) * dr
    return math.pi * (mom + pres)


def mass_flow_axisym(gas: Gas, line: Sequence[FlowPoint]) -> float:
    """Mass flow across a polyline of FlowPoints (axis -> wall)."""
    return sum(segment_mass_flow(gas, line[i], line[i + 1])
               for i in range(len(line) - 1))


def thrust_axisym(gas: Gas, line: Sequence[FlowPoint],
                  p_amb: float = 0.0) -> float:
    """Axial thrust across a polyline control surface (axis -> wall)."""
    return sum(segment_thrust(gas, line[i], line[i + 1], p_amb)
               for i in range(len(line) - 1))


def cf_axisym(gas: Gas, line: Sequence[FlowPoint], p_amb: float = 0.0) -> float:
    """Thrust coefficient C_F = F / (p0 A*) from a control-surface polyline."""
    return thrust_axisym(gas, line, p_amb) / (gas.p0_bar * math.pi)


def exit_uniformity(gas: Gas, line: Sequence[FlowPoint]):
    """Exit-flow quality metrics along a terminal line (axis -> lip).

    Returns dict with mean/RMS Mach deviation and max flow angle (radians)."""
    M = np.array([p.M(gas) for p in line])
    th = np.array([p.theta for p in line])
    return {
        "M_mean": float(M.mean()),
        "M_rms_dev": float(M.std()),
        "M_rel_rms": float(M.std() / M.mean()),
        "theta_max_abs": float(np.abs(th).max()),
    }
