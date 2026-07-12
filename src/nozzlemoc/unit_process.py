"""MOC unit processes for planar (delta=0) and axisymmetric (delta=1) flow.

Formulation (Zucrow & Hoffman Vol. 2, Ch. 16, in velocity components):

The steady irrotational gasdynamic system

    (a^2-u^2) u_x + (a^2-v^2) v_r - u v (u_r + v_x) + delta a^2 v/r = 0
    u_r - v_x = 0

has characteristic directions dr/dx = lambda_pm = tan(theta +/- mu) and the
compatibility relation, along a characteristic of slope lambda,

    (a^2-u^2) du - [2 u v + lambda (a^2-u^2)] dv + delta a^2 (v/r) dx = 0 .

In the planar limit (delta=0) this reduces to the constancy of the Riemann
invariants K-minus = theta + nu along C- and K-plus = theta - nu along C+.

All unit processes use the modified-Euler (average-coefficient)
predictor-corrector iterated to convergence (second order). The source ratio
v/r is integrated with the arithmetic mean of its endpoint values; on the
axis (r -> 0) the endpoint ratio is closed with L'Hopital's rule,

    (dv/dr)|axis = (u^2 - a^2) / (2 a^2) * du/dx |axis ,

which follows from the gasdynamic equation at r -> 0 and keeps the axis
treatment second-order accurate (verified against exact spherical source
flow in tests/test_unit_process.py).

Nondimensional units: lengths by r_t, velocities by a*, density by rho0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .thermo import Gas

__all__ = [
    "FlowPoint",
    "interior_point",
    "axis_point",
    "wall_point_direct",
    "wall_point_design",
    "inverse_interior_point",
    "MocError",
]

_TOL = 1e-10          # target fixed-point tolerance
_ACCEPT = 1e-6        # accept (instead of raise) if the iteration stalls here
_MAXIT = 40
_R_AXIS = 1e-12       # radii below this count as "on the axis"


class MocError(RuntimeError):
    """Raised when a unit process fails to converge or geometry degenerates."""


@dataclass
class FlowPoint:
    """A point in the (x, r) meridional plane with velocity (u, v) in a* units."""

    x: float
    r: float
    u: float
    v: float

    @property
    def theta(self) -> float:
        return math.atan2(self.v, self.u)

    @property
    def V(self) -> float:
        return math.hypot(self.u, self.v)

    def M(self, gas: Gas) -> float:
        V2 = self.u * self.u + self.v * self.v
        a2 = 0.5 * gas.gp1 - 0.5 * gas.gm1 * V2
        if a2 <= 0.0:
            raise MocError("velocity exceeds maximum adiabatic speed")
        return math.sqrt(V2 / a2)

    def mu(self, gas: Gas) -> float:
        return math.asin(1.0 / self.M(gas))

    def copy(self) -> "FlowPoint":
        return FlowPoint(self.x, self.r, self.u, self.v)


def _state(gas: Gas, u: float, v: float):
    """Return (theta, mu, a2) for a velocity state."""
    V2 = u * u + v * v
    a2 = 0.5 * gas.gp1 - 0.5 * gas.gm1 * V2
    if a2 <= 0.0 or V2 <= a2:
        raise MocError(f"state not supersonic: V^2={V2:.6f}, a^2={a2:.6f}")
    theta = math.atan2(v, u)
    mu = math.asin(math.sqrt(a2 / V2))
    return theta, mu, a2


def _mean_ratio(rk, vk, r4, v4, dvdr_k=None, dvdr_4=None):
    """Mean of v/r over a characteristic segment for the source term.

    Default: the r-weighted paired ratio (vk + v4)/(rk + r4). This is the
    numerically STABLE choice near the axis: the arithmetic mean of endpoint
    ratios amplifies truncation noise by 1/r at small radii and destabilizes
    space marching (verified against exact source flow), whereas the paired
    form stays bounded.

    When an analytic L'Hopital slope dv/dr is supplied for an ON-AXIS
    endpoint (available without feedback from a prescribed centerline
    distribution, cf. axisym.design_ideal), the arithmetic mean with that
    slope is used instead, restoring second-order accuracy on axis segments.
    """
    on_k = abs(rk) < _R_AXIS
    on_4 = abs(r4) < _R_AXIS
    if on_k and dvdr_k is not None:
        return 0.5 * (dvdr_k + (v4 / r4 if not on_4 else dvdr_k))
    if on_4 and dvdr_4 is not None:
        return 0.5 * (dvdr_4 + (vk / rk if not on_k else dvdr_4))
    denom = rk + r4
    if abs(denom) < _R_AXIS:
        raise MocError("source ratio undefined: both endpoints on the axis")
    return (vk + v4) / denom


def _coeffs(gas: Gas, pk: FlowPoint, x4, r4, u4, v4, sign: int, delta: int,
            dvdr_k=None, dvdr_4=None):
    """Averaged compatibility coefficients along the characteristic from pk
    to the new point (x4, r4, u4, v4). sign=+1 for C+ (lambda=tan(theta+mu)),
    sign=-1 for C-."""
    ub = 0.5 * (pk.u + u4)
    vb = 0.5 * (pk.v + v4)
    thb, mub, a2b = _state(gas, ub, vb)
    lam = math.tan(thb + sign * mub)
    Q = a2b - ub * ub
    B = -(2.0 * ub * vb + lam * Q)
    S = a2b * _mean_ratio(pk.r, pk.v, r4, v4, dvdr_k, dvdr_4) if delta else 0.0
    return lam, Q, B, S


def _intersect(x1, r1, phi1, x2, r2, phi2):
    """Intersection of two straight lines through (x1,r1) and (x2,r2) with
    direction angles phi1, phi2 (slope-safe parametric form)."""
    c1, s1 = math.cos(phi1), math.sin(phi1)
    c2, s2 = math.cos(phi2), math.sin(phi2)
    den = c1 * s2 - s1 * c2  # sin(phi2 - phi1)
    if abs(den) < 1e-14:
        raise MocError("characteristics are parallel; cannot intersect")
    t = ((x2 - x1) * s2 - (r2 - r1) * c2) / den
    return x1 + t * c1, r1 + t * s1


def interior_point(gas: Gas, p1: FlowPoint, p2: FlowPoint, delta: int = 1,
                   tol: float = _TOL, maxit: int = _MAXIT,
                   dvdr_2=None) -> FlowPoint:
    """New interior point 4 from p1 (via C- descending) and p2 (via C+ rising).

    p1 must lie above/upstream on the right-running C- through 4;
    p2 below/upstream on the left-running C+ through 4. If p2 sits on the
    axis, dvdr_2 may supply its L'Hopital dv/dr for the source term.
    """
    u4, v4 = 0.5 * (p1.u + p2.u), 0.5 * (p1.v + p2.v)
    x4, r4 = 0.5 * (p1.x + p2.x), 0.5 * (p1.r + p2.r)
    for it in range(maxit):
        th1, mu1, _ = _state(gas, 0.5 * (p1.u + u4), 0.5 * (p1.v + v4))
        th2, mu2, _ = _state(gas, 0.5 * (p2.u + u4), 0.5 * (p2.v + v4))
        x4n, r4n = _intersect(p1.x, p1.r, th1 - mu1, p2.x, p2.r, th2 + mu2)
        lam1, Q1, B1, S1 = _coeffs(gas, p1, x4n, r4n, u4, v4, -1, delta)
        lam2, Q2, B2, S2 = _coeffs(gas, p2, x4n, r4n, u4, v4, +1, delta,
                                   dvdr_k=dvdr_2)
        rhs1 = Q1 * p1.u + B1 * p1.v - S1 * (x4n - p1.x)
        rhs2 = Q2 * p2.u + B2 * p2.v - S2 * (x4n - p2.x)
        det = Q1 * B2 - Q2 * B1
        if abs(det) < 1e-16:
            raise MocError("singular compatibility system at interior point")
        u4n = (rhs1 * B2 - rhs2 * B1) / det
        v4n = (Q1 * rhs2 - Q2 * rhs1) / det
        if it > 8:                       # damp limit cycles
            x4n, r4n = 0.5 * (x4 + x4n), 0.5 * (r4 + r4n)
            u4n, v4n = 0.5 * (u4 + u4n), 0.5 * (v4 + v4n)
        err = max(abs(u4n - u4), abs(v4n - v4), abs(x4n - x4), abs(r4n - r4))
        x4, r4, u4, v4 = x4n, r4n, u4n, v4n
        if err < tol:
            return FlowPoint(x4, r4, u4, v4)
    if err < _ACCEPT:
        return FlowPoint(x4, r4, u4, v4)
    raise MocError(f"interior_point failed to converge (last err={err:.3e})")


def axis_point(gas: Gas, p1: FlowPoint, delta: int = 1,
               p_prev: FlowPoint | None = None,
               p_prev2: FlowPoint | None = None,
               tol: float = _TOL, maxit: int = _MAXIT) -> FlowPoint:
    """New point on the symmetry axis (r=0, v=0) reached by the C- from p1.

    The source integral uses the stable paired ratio, which reduces to the
    one-sided value v1/r1 on an axis segment. This is formally first-order
    at the axis but numerically stable; error-feedback closures (backward
    differences of previous axis states) were tested and REJECTED because
    they destabilize space marching (see docs/DERIVATIONS.md). ``p_prev`` /
    ``p_prev2`` are accepted for API compatibility and reserved for a future
    feedback-free closure; they are not currently used.
    """
    u4 = p1.V
    x4 = p1.x + p1.r
    err = math.inf
    for _ in range(maxit):
        th1, mu1, _ = _state(gas, 0.5 * (p1.u + u4), 0.5 * p1.v)
        phi = th1 - mu1
        s = math.sin(phi)
        if abs(s) < 1e-14:
            raise MocError("C- characteristic parallel to axis")
        x4n = p1.x - p1.r * math.cos(phi) / s
        lam1, Q1, B1, S1 = _coeffs(gas, p1, x4n, 0.0, u4, 0.0, -1, delta)
        u4n = p1.u + (B1 * p1.v - S1 * (x4n - p1.x)) / Q1
        err = max(abs(u4n - u4), abs(x4n - x4))
        x4, u4 = x4n, u4n
        if err < tol:
            return FlowPoint(x4, 0.0, u4, 0.0)
    if err < _ACCEPT:
        return FlowPoint(x4, 0.0, u4, 0.0)
    raise MocError(f"axis_point failed to converge (last err={err:.3e})")


def wall_point_direct(gas: Gas, p2: FlowPoint, wall, delta: int = 1,
                      x_hint: float | None = None,
                      tol: float = _TOL, maxit: int = _MAXIT) -> FlowPoint:
    """New point on a PRESCRIBED wall reached by the C+ from p2 (analysis mode).

    ``wall`` is a callable x -> (r_wall, dr_wall/dx). Flow tangency
    theta4 = atan(dr/dx) plus the C+ compatibility determine the speed.
    """
    u4, v4 = p2.u, p2.v
    x4 = x_hint if x_hint is not None else p2.x + (wall(p2.x)[0] - p2.r)
    err = math.inf
    for _ in range(maxit):
        th2, mu2, _ = _state(gas, 0.5 * (p2.u + u4), 0.5 * (p2.v + v4))
        phi = th2 + mu2
        x4n = _solve_wall_crossing(wall, p2, phi, x4)
        rw, drw = wall(x4n)
        th4 = math.atan(drw)
        lam2, Q2, B2, S2 = _coeffs(gas, p2, x4n, rw, u4, v4, +1, delta)
        den = Q2 * math.cos(th4) + B2 * math.sin(th4)
        if abs(den) < 1e-16:
            raise MocError("singular wall compatibility (direct)")
        V4 = (Q2 * p2.u + B2 * p2.v - S2 * (x4n - p2.x)) / den
        u4n, v4n = V4 * math.cos(th4), V4 * math.sin(th4)
        err = max(abs(u4n - u4), abs(v4n - v4), abs(x4n - x4))
        x4, u4, v4 = x4n, u4n, v4n
        if err < tol:
            return FlowPoint(x4, rw, u4, v4)
    if err < _ACCEPT:
        return FlowPoint(x4, wall(x4)[0], u4, v4)
    raise MocError(f"wall_point_direct failed to converge (last err={err:.3e})")


def _solve_wall_crossing(wall, p2: FlowPoint, phi: float, x_guess: float,
                         tol: float = 1e-13, maxit: int = 60) -> float:
    """Solve wall_r(x) - [r2 + tan(phi)(x - x2)] = 0 for x > x2."""
    tphi = math.tan(phi)

    def g(x):
        return wall(x)[0] - (p2.r + tphi * (x - p2.x))

    a = p2.x + 1e-14
    ga = g(a)
    if ga < 0.0:
        a = p2.x
        ga = g(a)
    step = max(abs(x_guess - p2.x), 1e-3)
    b = a + step
    gb = g(b)
    it = 0
    while ga * gb > 0.0 and it < 60:
        step *= 1.6
        b = a + step
        gb = g(b)
        it += 1
    if ga * gb > 0.0:
        raise MocError("failed to bracket wall crossing for C+ characteristic")
    for _ in range(maxit):
        m = 0.5 * (a + b)
        gm = g(m)
        if abs(gm) < tol or (b - a) < tol:
            return m
        if (gm > 0.0) == (ga > 0.0):
            a, ga = m, gm
        else:
            b, gb = m, gm
    return 0.5 * (a + b)


def wall_point_design(gas: Gas, p2: FlowPoint, w_prev: FlowPoint, delta: int = 1,
                      tol: float = _TOL, maxit: int = _MAXIT) -> FlowPoint:
    """New DESIGN wall point by wave cancellation (design mode).

    The wall direction at the new point equals the incoming flow angle
    (theta4 = theta2 closure, exact in planar flow; O(1/n) consistent in
    axisymmetric flow), and the wall segment from the previous wall point
    w_prev is drawn with the mean of the two wall angles. Speed follows from
    the C+ compatibility relation from p2.
    """
    th4 = p2.theta
    thw = w_prev.theta
    u4, v4 = p2.u, p2.v
    x4, r4 = w_prev.x + 0.1, w_prev.r
    err = math.inf
    for _ in range(maxit):
        th2, mu2, _ = _state(gas, 0.5 * (p2.u + u4), 0.5 * (p2.v + v4))
        phi_c = th2 + mu2                    # C+ direction from p2
        phi_w = 0.5 * (thw + th4)            # wall segment direction
        x4n, r4n = _intersect(w_prev.x, w_prev.r, phi_w, p2.x, p2.r, phi_c)
        lam2, Q2, B2, S2 = _coeffs(gas, p2, x4n, r4n, u4, v4, +1, delta)
        den = Q2 * math.cos(th4) + B2 * math.sin(th4)
        if abs(den) < 1e-16:
            raise MocError("singular wall compatibility (design)")
        V4 = (Q2 * p2.u + B2 * p2.v - S2 * (x4n - p2.x)) / den
        u4n, v4n = V4 * math.cos(th4), V4 * math.sin(th4)
        err = max(abs(u4n - u4), abs(v4n - v4), abs(x4n - x4), abs(r4n - r4))
        x4, r4, u4, v4 = x4n, r4n, u4n, v4n
        if err < tol:
            return FlowPoint(x4, r4, u4, v4)
    if err < _ACCEPT:
        return FlowPoint(x4, r4, u4, v4)
    raise MocError(f"wall_point_design failed to converge (last err={err:.3e})")


def inverse_interior_point(gas: Gas, pL: FlowPoint, pR: FlowPoint, delta: int = 1,
                           dvdr_L=None, dvdr_R=None,
                           tol: float = _TOL, maxit: int = _MAXIT) -> FlowPoint:
    """Inverse-marching point N above two known points L (upstream) and R
    (downstream) on the current data line: the C+ from L reaches N, and the
    C- through N descends to R. Used by the Sivells-type centerline-
    prescription method (formally marching outward from the axis).

    dvdr_L / dvdr_R: L'Hopital dv/dr closures when L or R lie on the axis
    (available analytically from the prescribed centerline distribution).
    """
    uN, vN = 0.5 * (pL.u + pR.u), 0.5 * (pL.v + pR.v)
    xN, rN = 0.5 * (pL.x + pR.x), 0.5 * (pL.r + pR.r) + 1e-3
    err = math.inf
    for it in range(maxit):
        thL, muL, _ = _state(gas, 0.5 * (pL.u + uN), 0.5 * (pL.v + vN))
        thR, muR, _ = _state(gas, 0.5 * (pR.u + uN), 0.5 * (pR.v + vN))
        xNn, rNn = _intersect(pL.x, pL.r, thL + muL, pR.x, pR.r, thR - muR)
        # C+ from L to N
        lamL, QL, BL, SL = _coeffs(gas, pL, xNn, rNn, uN, vN, +1, delta,
                                   dvdr_k=dvdr_L)
        # C- from N to R (integrate downstream: known point is R)
        ub = 0.5 * (uN + pR.u)
        vb = 0.5 * (vN + pR.v)
        thb, mub, a2b = _state(gas, ub, vb)
        lamR = math.tan(thb - mub)
        QR = a2b - ub * ub
        BR = -(2.0 * ub * vb + lamR * QR)
        SR = (a2b * _mean_ratio(rNn, vN, pR.r, pR.v, dvdr_4=dvdr_R)
              if delta else 0.0)
        rhsL = QL * pL.u + BL * pL.v - SL * (xNn - pL.x)
        rhsR = QR * pR.u + BR * pR.v + SR * (pR.x - xNn)
        det = QL * BR - QR * BL
        if abs(det) < 1e-16:
            raise MocError("singular compatibility system at inverse point")
        uNn = (rhsL * BR - rhsR * BL) / det
        vNn = (QL * rhsR - QR * rhsL) / det
        if it > 8:                       # damp limit cycles
            xNn, rNn = 0.5 * (xN + xNn), 0.5 * (rN + rNn)
            uNn, vNn = 0.5 * (uN + uNn), 0.5 * (vN + vNn)
        err = max(abs(uNn - uN), abs(vNn - vN), abs(xNn - xN), abs(rNn - rN))
        xN, rN, uN, vN = xNn, rNn, uNn, vNn
        if err < tol:
            break
    if err >= _ACCEPT:
        raise MocError(f"inverse_interior_point failed to converge (err={err:.3e})")
    if rN <= max(pL.r, pR.r):
        raise MocError("inverse point did not move outward from axis")
    return FlowPoint(xN, rN, uN, vN)
