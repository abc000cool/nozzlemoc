"""Axisymmetric MOC engines: direct analysis and nozzle design.

Three engines are provided.

1. ``march_direct``: space-marching analysis of a PRESCRIBED wall from a
   transonic initial-value line (Sauer). Used for analyzing Rao-TOP bells,
   truncated contours, and boundary-layer-corrected geometries.

2. ``design_mln_sharp``: sharp-corner (centered-fan) minimum-length nozzle.
   The corner fan is locally planar (nu_i = theta_i at the corner point);
   every subsequent unit process carries the full axisymmetric source term,
   so the region is non-simple and the planar half-turning theorem
   theta_max = nu(Me)/2 no longer holds: theta_max is found by secant
   iteration on the computed axis Mach number. The wall is built by
   wave-cancellation closure (see unit_process.wall_point_design).

3. ``design_ideal``: Foelsch/Sivells-type ideal (uniform-exit) contour from a
   PRESCRIBED centerline Mach distribution, marching the characteristic mesh
   outward from the axis (inverse marching) and locating the wall where the
   accumulated mass flow across each left-running characteristic equals the
   choked throat mass flow. Truncating this contour yields the TIC family.

References: Zucrow & Hoffman Vol. 2 Ch. 16-17; Sivells AEDC-TR-78-63;
Foelsch (1949) doi:10.2514/8.11758.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .thermo import Gas
from . import unit_process as _up
from .unit_process import (FlowPoint, MocError, axis_point, interior_point,
                           inverse_interior_point, wall_point_design,
                           wall_point_direct)
from .startline import sauer_ivl, sauer_alpha, sauer_throat_shift
from .performance import (cf_axisym, exit_uniformity, mass_flow_axisym,
                          mdot_star_axisym, segment_mass_flow, segment_thrust)

__all__ = ["march_direct", "design_mln_sharp", "design_ideal",
           "DirectMarchResult", "AxiMLNResult", "AxiIdealResult"]


# --------------------------------------------------------------------------
# 1. Direct (analysis) march over a prescribed wall
# --------------------------------------------------------------------------

@dataclass
class DirectMarchResult:
    gas: Gas
    lines: list                       # list[list[FlowPoint]] vertical data lines
    wall_points: list                 # list[FlowPoint] on the wall
    mdot_err_rel: float               # max relative mass-flow drift
    ivl: list                         # the initial-value line used

    def wall_arrays(self):
        x = np.array([p.x for p in self.wall_points])
        r = np.array([p.r for p in self.wall_points])
        M = np.array([p.M(self.gas) for p in self.wall_points])
        th = np.array([p.theta for p in self.wall_points])
        return x, r, M, th

    def wall_pressure(self):
        """(x, p/p0) along the wall."""
        x = np.array([p.x for p in self.wall_points])
        pp0 = np.array([
            self.gas.rho_bar_from_V(p.u, p.v) ** self.gas.gamma
            for p in self.wall_points])
        return x, pp0


def _interp_state(rs, us, vs, r):
    """Quadratic (3-point Lagrange) interpolation of (u, v) on a vertical
    data line sorted by radius."""
    n = len(rs)
    if r <= rs[0]:
        return us[0], vs[0]
    if r >= rs[-1]:
        return us[-1], vs[-1]
    j = int(np.searchsorted(rs, r))
    j0 = min(max(j - 1, 0), n - 3)
    r0, r1, r2 = rs[j0], rs[j0 + 1], rs[j0 + 2]
    L0 = (r - r1) * (r - r2) / ((r0 - r1) * (r0 - r2))
    L1 = (r - r0) * (r - r2) / ((r1 - r0) * (r1 - r2))
    L2 = (r - r0) * (r - r1) / ((r2 - r0) * (r2 - r1))
    return (us[j0] * L0 + us[j0 + 1] * L1 + us[j0 + 2] * L2,
            vs[j0] * L0 + vs[j0 + 1] * L1 + vs[j0 + 2] * L2)


def march_direct(gas: Gas, wall, x_end: float, ivl=None, Rc: float = 2.0,
                 n_line: int = 41, M_ivl: float = 1.15, cfl: float = 0.8,
                 max_steps: int = 200000) -> DirectMarchResult:
    """March the axisymmetric flow through a prescribed wall (analysis mode).

    Hartree grid scheme: data lives on vertical lines with a proportional
    radial grid r_j = (j/(K-1)) r_wall(x); each new point traces its C- and
    C+ back to the previous line (quadratic interpolation), and the averaged
    compatibility relations are solved for (u, v). The step size obeys a
    CFL-like domain-of-dependence limit. This keeps uniform radial
    resolution for arbitrarily long nozzles (characteristic-mesh marching
    degrades its near-axis cell size).

    Parameters
    ----------
    wall : callable x -> (r_wall, dr_wall/dx); must be consistent with the
        Sauer throat arc near x=0 if the default IVL is used.
    x_end : stop once the marching front passes this station.
    ivl : optional list[FlowPoint] initial vertical line (axis->wall). If
        None, a Sauer IVL with curvature ``Rc`` and ``n_line`` points is
        generated.
    """
    if ivl is None:
        ivl, _, _ = sauer_ivl(gas, Rc=Rc, n=n_line, M_axis=M_ivl)
    K = len(ivl)
    line = list(ivl)
    lines = [line]
    wall_pts = [line[-1]]
    mdot0 = mass_flow_axisym(gas, line)
    mdot_err = 0.0
    x_i = line[0].x
    eta = np.linspace(0.0, 1.0, K)
    for _ in range(max_steps):
        rs = np.array([p.r for p in line])
        us = np.array([p.u for p in line])
        vs = np.array([p.v for p in line])
        # CFL-like step from the steepest characteristic on the line
        lam_max = 0.0
        for p in line:
            th, mu = p.theta, p.mu(gas)
            lam_max = max(lam_max, abs(math.tan(th + mu)),
                          abs(math.tan(th - mu)))
        spacing = float(np.min(np.diff(rs))) if K > 1 else 0.1
        dx = cfl * spacing / max(lam_max, 1e-9)
        dx = min(dx, x_end - x_i)
        x_n = x_i + dx
        rw_n, drw_n = wall(x_n)
        new = []
        for j in range(K):
            r_new = float(eta[j]) * rw_n
            if j == 0:
                # axis: v = 0, C- compatibility from the interpolated foot
                u4 = us[0]
                for _ in range(12):
                    thb, mub, _ = _up._state(gas, 0.5 * (us[0] + u4), 0.0)
                    r_f = -math.tan(thb - mub) * dx
                    uf, vf = _interp_state(rs, us, vs, r_f)
                    pf = FlowPoint(x_i, r_f, uf, vf)
                    _, Q, B, S = _up._coeffs(gas, pf, x_n, 0.0, u4, 0.0,
                                             -1, 1)
                    u4n = uf + (B * vf - S * dx) / Q
                    if abs(u4n - u4) < 1e-12:
                        u4 = u4n
                        break
                    u4 = u4n
                new.append(FlowPoint(x_n, 0.0, u4, 0.0))
            elif j == K - 1:
                # wall: tangency + C+ compatibility
                th4 = math.atan(drw_n)
                u4 = us[-1] * math.cos(th4)
                v4 = us[-1] * math.sin(th4)
                V4 = math.hypot(us[-1], vs[-1])
                for _ in range(12):
                    thb, mub, _ = _up._state(gas, 0.5 * (us[-1] + u4),
                                             0.5 * (vs[-1] + v4))
                    r_f = r_new - math.tan(thb + mub) * dx
                    uf, vf = _interp_state(rs, us, vs, r_f)
                    pf = FlowPoint(x_i, r_f, uf, vf)
                    _, Q, B, S = _up._coeffs(gas, pf, x_n, r_new, u4, v4,
                                             +1, 1)
                    den = Q * math.cos(th4) + B * math.sin(th4)
                    V4n = (Q * uf + B * vf - S * dx) / den
                    u4n, v4n = V4n * math.cos(th4), V4n * math.sin(th4)
                    if abs(V4n - V4) < 1e-12:
                        u4, v4 = u4n, v4n
                        break
                    u4, v4, V4 = u4n, v4n, V4n
                new.append(FlowPoint(x_n, r_new, u4, v4))
            else:
                u4, v4 = _interp_state(rs, us, vs, r_new)
                for _ in range(12):
                    # C- foot
                    thm, mum, _ = _up._state(gas, u4, v4)
                    ufm, vfm = _interp_state(
                        rs, us, vs, r_new - math.tan(thm - mum) * dx)
                    thb, mub, _ = _up._state(gas, 0.5 * (ufm + u4),
                                             0.5 * (vfm + v4))
                    r_fm = r_new - math.tan(thb - mub) * dx
                    ufm, vfm = _interp_state(rs, us, vs, r_fm)
                    pfm = FlowPoint(x_i, r_fm, ufm, vfm)
                    _, Q1, B1, S1 = _up._coeffs(gas, pfm, x_n, r_new,
                                                u4, v4, -1, 1)
                    # C+ foot
                    thb, mub, _ = _up._state(gas, 0.5 * (ufm + u4),
                                             0.5 * (vfm + v4))
                    thp, mup, _ = _up._state(gas, u4, v4)
                    r_fp0 = r_new - math.tan(thp + mup) * dx
                    ufp, vfp = _interp_state(rs, us, vs, r_fp0)
                    thb2, mub2, _ = _up._state(gas, 0.5 * (ufp + u4),
                                               0.5 * (vfp + v4))
                    r_fp = r_new - math.tan(thb2 + mub2) * dx
                    ufp, vfp = _interp_state(rs, us, vs, max(r_fp, 0.0))
                    pfp = FlowPoint(x_i, max(r_fp, 1e-14), ufp, vfp)
                    _, Q2, B2, S2 = _up._coeffs(gas, pfp, x_n, r_new,
                                                u4, v4, +1, 1)
                    rhs1 = Q1 * ufm + B1 * vfm - S1 * dx
                    rhs2 = Q2 * ufp + B2 * vfp - S2 * dx
                    det = Q1 * B2 - Q2 * B1
                    if abs(det) < 1e-16:
                        raise MocError("singular Hartree interior system")
                    u4n = (rhs1 * B2 - rhs2 * B1) / det
                    v4n = (Q1 * rhs2 - Q2 * rhs1) / det
                    if max(abs(u4n - u4), abs(v4n - v4)) < 1e-12:
                        u4, v4 = u4n, v4n
                        break
                    u4, v4 = u4n, v4n
                new.append(FlowPoint(x_n, r_new, u4, v4))
        lines.append(new)
        wall_pts.append(new[-1])
        mdot_err = max(mdot_err,
                       abs(mass_flow_axisym(gas, new) - mdot0) / mdot0)
        line = new
        x_i = x_n
        if x_i >= x_end - 1e-12:
            break
    else:
        raise MocError("march_direct exceeded max_steps before reaching x_end")
    return DirectMarchResult(gas=gas, lines=lines, wall_points=wall_pts,
                             mdot_err_rel=mdot_err, ivl=list(ivl))


# --------------------------------------------------------------------------
# 2. Sharp-corner axisymmetric MLN design
# --------------------------------------------------------------------------

@dataclass
class AxiMLNResult:
    gas: Gas
    Me_target: float
    n: int
    theta_max: float                  # converged corner angle (radians)
    theta_max_planar: float           # nu(Me)/2 for comparison
    wall_x: np.ndarray = None
    wall_r: np.ndarray = None
    wall_theta: np.ndarray = None
    wall_points: list = field(default_factory=list)
    lines: list = field(default_factory=list)      # C- lines (axis->wall)
    cf_truncation: np.ndarray = None  # C_F of nozzle truncated at each wall pt
    Me_achieved: float = 0.0          # mass-flux-weighted exit Mach
    exit_metrics: dict = field(default_factory=dict)
    cf_vacuum: float = 0.0
    hit_stability_limit: bool = False # theta_max capped by mesh folding

    @property
    def length(self) -> float:
        return float(self.wall_x[-1])

    @property
    def exit_radius(self) -> float:
        return float(self.wall_r[-1])

    def wall_fn(self):
        xs, rs = self.wall_x, self.wall_r
        drdx = np.gradient(rs, xs)

        def wallf(x):
            return (float(np.interp(x, xs, rs)), float(np.interp(x, xs, drdx)))
        return wallf


def _corner_state(gas: Gas, th: float) -> FlowPoint:
    """Fan state at the sharp corner (0, 1): locally planar Prandtl-Meyer,
    nu = theta (expansion from M = 1)."""
    M = float(gas.inv_prandtl_meyer(float(th)))
    V = float(gas.V_from_M(M))
    return FlowPoint(0.0, 1.0, V * math.cos(th), V * math.sin(th))


def _mass_weighted_mach(gas: Gas, line) -> float:
    """Mass-flux-weighted mean Mach number across a control-surface line."""
    num = den = 0.0
    for a, b in zip(line[:-1], line[1:]):
        dm = abs(segment_mass_flow(gas, a, b))
        num += dm * 0.5 * (a.M(gas) + b.M(gas))
        den += dm
    return num / den


def _march_sharp_corner(gas: Gas, thetas: np.ndarray, m0: int | None = None,
                        theta_lip_tol: float = 5e-4, max_wall: int = 2000):
    """One full sharp-corner march for a given fan-angle vector.

    Phase 1 (kernel, Goursat): the leading fan characteristic is a straight
    line carrying the uniform post-epsilon state, discretized with m0 points;
    each subsequent fan characteristic is marched point-by-point against the
    previous one (all segments span a single cell), ending at an axis point.

    Phase 2 (cancellation): successive C- lines are emitted from design wall
    points (wave-cancellation closure); each line runs from the new wall
    point down to a new axis point. Marching stops when the wall angle
    reaches ~0 (all corner waves cancelled).

    Returns (wall_points, lines, Me_massmean, cf_per_wall_point).
    """
    n = len(thetas)
    m = m0 if m0 is not None else max(n // 2, 12)
    prev_axis = None
    prev_axis2 = None

    def new_axis(p1):
        nonlocal prev_axis, prev_axis2
        ax = axis_point(gas, p1, delta=1, p_prev=prev_axis,
                        p_prev2=prev_axis2)
        prev_axis2, prev_axis = prev_axis, ax
        return ax

    # ---- phase 1: leading characteristic (straight, uniform state)
    p0 = _corner_state(gas, thetas[0])
    th0 = p0.theta
    mu0 = p0.mu(gas)
    phi0 = th0 - mu0
    # points from the corner down to near the axis, then the axis foot
    ts = np.linspace(0.0, 1.0 - 1e-3, m)
    L0 = -1.0 / math.sin(phi0)          # ray length from r=1 to r~0
    line = [FlowPoint(t * L0 * math.cos(phi0), 1.0 + t * L0 * math.sin(phi0),
                      p0.u, p0.v) for t in ts]
    line.append(new_axis(line[-1]))

    def _trim_axis_tail(pts):
        """Drop tail points whose cell has collapsed (consecutive
        characteristics merging near the axis make the interior intersection
        ill-conditioned). Fires only on a genuine spacing collapse; index
        bookkeeping is wall-anchored so tail dropping is safe."""
        while len(pts) > 3:
            d1 = math.hypot(pts[-1].x - pts[-2].x, pts[-1].r - pts[-2].r)
            d2 = math.hypot(pts[-2].x - pts[-3].x, pts[-2].r - pts[-3].r)
            if d1 < 0.2 * d2:
                pts.pop()
            else:
                break
        return pts

    # ---- phase 1: remaining fan characteristics
    for i in range(1, n):
        new = [_corner_state(gas, thetas[i])]
        for j in range(1, len(line)):
            new.append(interior_point(gas, new[j - 1], line[j], delta=1))
        _trim_axis_tail(new)
        new.append(new_axis(new[-1]))
        line = new

    # ---- phase 2: wall-cancellation region
    w_prev = _corner_state(gas, thetas[-1])   # wall starts at corner, theta_max
    wall_points = []
    cf_wall = []
    lines = []
    G = line                                  # current C- line (wall->axis)
    for _ in range(max_wall):
        try:
            W = wall_point_design(gas, G[1], w_prev, delta=1)
            new = [W]
            for j in range(1, len(G) - 1):
                new.append(interior_point(gas, new[j - 1], G[j + 1], delta=1))
            _trim_axis_tail(new)
            new.append(new_axis(new[-1]))
        except MocError:
            # near the lip the residual waves vanish and neighboring
            # characteristics become parallel; accept termination if the
            # wall is already nearly horizontal (design converged)
            if wall_points and abs(wall_points[-1].theta) < math.radians(2.0):
                break
            raise
        wall_points.append(W)
        w_prev = W
        G = new
        lines.append(list(reversed(G)))       # axis -> wall orientation
        cf_wall.append(cf_axisym(gas, lines[-1]))
        if abs(W.theta) < theta_lip_tol:
            break
    Me_mean = _mass_weighted_mach(gas, lines[-1])
    return wall_points, lines, Me_mean, np.array(cf_wall)


def design_mln_sharp(gas: Gas, Me: float, n: int = 80,
                     theta_min_deg: float = 0.05,
                     tol_M: float = 1e-8, max_iter: int = 25) -> AxiMLNResult:
    """Design a sharp-corner axisymmetric MLN for exit Mach ``Me``.

    theta_max is iterated (secant) so the MASS-FLUX-WEIGHTED mean Mach over
    the terminal characteristic equals ``Me``; the planar half-turning value
    nu(Me)/2 seeds the iteration. Note: unlike the planar case, the naive
    wave-cancellation wall cannot deliver a perfectly uniform exit in
    axisymmetric flow (the source term keeps generating disturbances); the
    residual exit nonuniformity is reported in ``exit_metrics`` and is one of
    the quantified results of the study.
    """
    nu_e = float(gas.prandtl_meyer(Me))
    th_pl = 0.5 * nu_e
    th_min = math.radians(theta_min_deg)

    def run(th_max):
        thetas = np.linspace(th_min, th_max, n)
        return _march_sharp_corner(gas, thetas)

    hit_limit = False

    def safe_run(t, t_fallback):
        """run(t); on a marching failure (theta_max beyond the mesh-folding
        stability boundary of the cancellation design) bisect toward the
        last known-good value. Returns (t, result) or (None, None)."""
        nonlocal hit_limit
        for _ in range(8):
            try:
                return t, run(t)
            except MocError:
                hit_limit = True
                t = 0.5 * (t + t_fallback)
        return None, None

    # secant on f(theta_max) = Me_massmean - Me; the axisymmetric root sits
    # near half the planar half-turning angle (axis focusing), so seed there
    t0, res0 = safe_run(0.45 * th_pl, 0.3 * th_pl)
    if res0 is None:
        raise MocError(f"sharp-corner design failed for Me={Me}")
    f0 = res0[2] - Me
    t1, res1 = safe_run(0.58 * th_pl, t0)
    if res1 is None:
        t1, res1, f1 = t0, res0, f0
    else:
        f1 = res1[2] - Me
    for _ in range(max_iter):
        if abs(f1) < tol_M or f1 == f0:
            break
        t2 = t1 - f1 * (t1 - t0) / (f1 - f0)
        t2 = min(max(t2, 0.1 * th_pl), 0.49 * float(gas.nu_max))
        t_new, res_new = safe_run(t2, t1)
        if res_new is None:
            # stability boundary: keep the best stable design found
            break
        t0, f0 = t1, f1
        t1, res1 = t_new, res_new
        f1 = res1[2] - Me
    wall_points, lines, M_ach, cf_line = res1

    # trim degenerate lip points (x must increase along the wall)
    while len(wall_points) > 2 and wall_points[-1].x <= wall_points[-2].x:
        wall_points = wall_points[:-1]
        lines = lines[:-1]
        cf_line = cf_line[:-1]

    res = AxiMLNResult(gas=gas, Me_target=Me, n=n, theta_max=t1,
                       theta_max_planar=th_pl, wall_points=wall_points,
                       lines=lines, cf_truncation=cf_line, Me_achieved=M_ach,
                       hit_stability_limit=hit_limit and abs(M_ach - Me) > tol_M)
    res.wall_x = np.array([0.0] + [p.x for p in wall_points])
    res.wall_r = np.array([1.0] + [p.r for p in wall_points])
    res.wall_theta = np.array([t1] + [p.theta for p in wall_points])
    res.exit_metrics = exit_uniformity(gas, lines[-1])
    res.cf_vacuum = float(cf_line[-1])
    return res


# --------------------------------------------------------------------------
# 3. Sivells-type ideal contour from a prescribed centerline distribution
# --------------------------------------------------------------------------

@dataclass
class AxiIdealResult:
    gas: Gas
    Me: float
    Rc: float
    x_axis_uniform: float             # station where centerline reaches Me
    wall_x: np.ndarray = None
    wall_r: np.ndarray = None
    wall_theta: np.ndarray = None
    wall_M: np.ndarray = None
    wall_points: list = field(default_factory=list)
    cf_truncation: np.ndarray = None  # running C_F at each wall point
    terminal_line: list = field(default_factory=list)
    exit_metrics: dict = field(default_factory=dict)
    slope_consistency: float = 0.0    # max |flow angle - contour slope| (rad)
    splice_gap: float = 0.0           # radial gap arc vs first MOC wall point
    cf_vacuum: float = 0.0

    @property
    def length(self) -> float:
        return float(self.wall_x[-1])

    @property
    def exit_radius(self) -> float:
        return float(self.wall_r[-1])

    def truncate(self, fraction: float):
        """Truncated-ideal contour (TIC): wall up to fraction of full length.
        Returns (x, r, C_F_at_cut, Me_wall_at_cut)."""
        xc = fraction * self.length
        k = int(np.searchsorted(self.wall_x, xc))
        k = max(2, min(k, len(self.wall_x) - 1))
        return (self.wall_x[:k], self.wall_r[:k],
                float(self.cf_truncation[k - 1]), float(self.wall_M[k - 1]))

    def wall_fn(self):
        xs, rs = self.wall_x, self.wall_r
        drdx = np.gradient(rs, xs)

        def wallf(x):
            return (float(np.interp(x, xs, rs)), float(np.interp(x, xs, drdx)))
        return wallf


def _centerline_quintic(gas: Gas, Me: float, Rc: float, x_end: float):
    """Prescribed centerline M(x): quintic smoothstep from (M0, x0) to
    (Me, x_end) with zero slope and curvature at both ends (monotone by
    construction), constant Me beyond. x0 is placed at the Sauer-solution
    station where the axis reaches M0, giving a physically sensible throat
    offset; the smoothstep does not slope-match Sauer (Sivells' full
    matching is a documented refinement, see docs/DERIVATIONS.md)."""
    alpha = sauer_alpha(gas, Rc)
    M0 = 1.15
    x0 = (2.0 * (M0 - 1.0) / gas.gp1) / alpha + gas.gp1 * alpha / 8.0
    L = x_end - x0
    if L <= 0:
        raise ValueError("x_end too small for the centerline prescription")

    def M_of_x(x):
        x = np.asarray(x, dtype=float)
        t = np.clip((x - x0) / L, 0.0, 1.0)
        st = t ** 3 * (10.0 - 15.0 * t + 6.0 * t * t)   # quintic smoothstep
        M = M0 + (Me - M0) * st
        return np.where(x >= x_end, Me, M)
    return M_of_x, x0


def design_ideal(gas: Gas, Me: float, Rc: float = 2.0,
                 x_uniform: float | None = None, n_axis: int = 320,
                 theta_lip_tol: float = 2e-3) -> AxiIdealResult:
    """Design an ideal (uniform-exit) axisymmetric contour, TIC parent.

    Parameters
    ----------
    Me : design exit Mach number.
    Rc : throat wall radius of curvature (units of r_t) for the transonic
        startline slope of the prescription.
    x_uniform : station where the centerline reaches Me (sets nozzle length;
        longer = more gradual = closer to uniform exit). Default: a 12-degree
        equivalent-cone length.
    n_axis : number of axis stations (mesh resolution).
    """
    r_exit_1d = math.sqrt(float(gas.area_ratio(Me)))
    if x_uniform is None:
        x_uniform = max((r_exit_1d - 1.0) / math.tan(math.radians(12.0)) * 1.5,
                        5.0)
    M_of_x, x0 = _centerline_quintic(gas, Me, Rc, x_uniform)
    mu_e = math.asin(1.0 / Me)
    # The C+ line from the uniform station climbs ~ tan(mu) dx/2 per row and
    # consumes one downstream axis point per row: margin >= 2 r_e / tan(mu_e).
    x_max = x_uniform + 2.4 * r_exit_1d / math.tan(mu_e)
    xs = np.linspace(x0, x_max, n_axis)
    Ms = np.asarray(M_of_x(xs))
    if np.any(np.diff(Ms) < -1e-12):
        raise ValueError("centerline prescription is not monotone; "
                         "increase x_uniform (nozzle too short for Me)")
    Vs = np.asarray(gas.V_from_M(Ms))
    # L'Hopital axis closure for the source term on the first row:
    # dv/dr|axis = (u^2 - a^2)/(2 a^2) du/dx from the prescription itself
    a2s = np.asarray(gas.a2_bar(Vs ** 2))
    dvdr_axis = (Vs ** 2 - a2s) / (2.0 * a2s) * np.gradient(Vs, xs)
    row = {k: FlowPoint(float(xs[k]), 0.0, float(Vs[k]), 0.0)
           for k in range(n_axis)}
    mdot_target = mdot_star_axisym(gas)
    mdot_acc = {k: 0.0 for k in range(n_axis)}
    thrust_acc = {k: 0.0 for k in range(n_axis)}
    terminated: dict[int, FlowPoint] = {}
    cf_at_wall: dict[int, float] = {}
    term_line_of: dict[int, list] = {}
    line_pts = {k: [row[k]] for k in range(n_axis)}
    lip_found = False
    lip_k = None
    max_rows = n_axis
    for j in range(max_rows):
        new_row = {}
        ks = sorted(row.keys())
        is_axis_row = (j == 0)
        for k in ks:
            if k + 1 not in row or k in terminated:
                continue
            try:
                N = inverse_interior_point(
                    gas, row[k], row[k + 1], delta=1,
                    dvdr_L=float(dvdr_axis[k]) if is_axis_row else None,
                    dvdr_R=float(dvdr_axis[k + 1]) if is_axis_row else None)
            except MocError:
                continue
            seg_m = segment_mass_flow(gas, row[k], N)
            seg_f = segment_thrust(gas, row[k], N)
            if mdot_acc[k] + seg_m >= mdot_target:
                # wall point: linear interpolation in accumulated mass flow
                fr = (mdot_target - mdot_acc[k]) / seg_m
                P = row[k]
                W = FlowPoint(P.x + fr * (N.x - P.x), P.r + fr * (N.r - P.r),
                              P.u + fr * (N.u - P.u), P.v + fr * (N.v - P.v))
                terminated[k] = W
                cf_at_wall[k] = ((thrust_acc[k] + segment_thrust(gas, P, W))
                                 / (gas.p0_bar * math.pi))
                term_line_of[k] = line_pts[k] + [W]
                if (abs(W.theta) < theta_lip_tol
                        and abs(W.M(gas) - Me) < 5e-3 * Me):
                    lip_found = True
                    lip_k = k
                    break
            else:
                mdot_acc[k] += seg_m
                thrust_acc[k] += seg_f
                new_row[k] = N
                line_pts[k].append(N)
        if lip_found or not new_row:
            break
        row = new_row
    if not terminated:
        raise MocError("design_ideal: no wall points found; increase n_axis")
    if not lip_found:
        # accept the most-downstream wall point as the lip (warn via metric)
        lip_k = max(terminated.keys())
    ks = sorted(k for k in terminated.keys() if k <= lip_k)
    wall_pts = [terminated[k] for k in ks]
    res = AxiIdealResult(gas=gas, Me=Me, Rc=Rc, x_axis_uniform=x_uniform,
                         wall_points=wall_pts)
    res.wall_x = np.array([p.x for p in wall_pts])
    res.wall_r = np.array([p.r for p in wall_pts])
    res.wall_theta = np.array([p.theta for p in wall_pts])
    res.wall_M = np.array([p.M(gas) for p in wall_pts])
    res.cf_truncation = np.array([cf_at_wall[k] for k in ks])
    res.cf_vacuum = float(res.cf_truncation[-1])
    res.terminal_line = term_line_of[lip_k]
    res.exit_metrics = exit_uniformity(gas, res.terminal_line)
    # wall slope consistency: flow angle vs numerical contour slope
    if len(res.wall_x) > 4:
        slope = np.gradient(res.wall_r, res.wall_x)
        res.slope_consistency = float(
            np.nanmax(np.abs(np.arctan(slope[2:-2]) - res.wall_theta[2:-2])))
    # splice gap vs throat arc r = 1 + Rc - sqrt(Rc^2 - x^2)
    xw0 = float(res.wall_x[0])
    if abs(xw0) < Rc:
        r_arc = 1.0 + Rc - math.sqrt(Rc * Rc - xw0 * xw0)
        res.splice_gap = float(abs(r_arc - res.wall_r[0]))
    return res
