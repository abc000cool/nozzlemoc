"""Compressible turbulent boundary-layer displacement correction.

Method (Sivells-style integral coupling, modernized):

* Karman momentum integral along the wall arc s for a body of revolution:

      d(theta)/ds + theta [ (2 + H - Me^2)/ue due/ds + (1/rw) drw/ds ] = Cf/2

* Skin friction: Van Driest II in the Hopkins-Inouye (1971, AIAA J. 9:993)
  form, with the Karman-Schoenherr incompressible correlation

      Cf_inc = 1 / (17.08 (log10 Re_theta_inc)^2 + 25.11 log10 Re_theta_inc
               + 6.012),      Re_theta_inc = (mu_e/mu_w) Re_theta,
      Cf = Cf_inc / Fc,       Fc = m / (asin(alpha) + asin(beta))^2,

  with m = r_rec (gamma-1)/2 Me^2, F = Tw/Te, A = sqrt(m/F),
  B = (1 + m - F)/F, alpha = (2A^2 - B)/sqrt(4A^2 + B^2),
  beta = B/sqrt(4A^2 + B^2). Adiabatic wall: Tw = Taw = Te (1 + m).

* Shape factor H = delta*/theta evaluated by direct quadrature of a 1/7-power
  velocity profile with a Crocco-Busemann temperature profile

      T/Te = Tw/Te + (Taw - Tw)/Te (u/ue) - (Taw/Te - 1)(u/ue)^2 ,

  which recovers H -> 1.286 as Me -> 0 and grows with Mach number.

* Displacement: delta* = H theta; the physical wall is the inviscid contour
  offset by delta* along the local outward normal (design mode), or the
  effective inviscid contour is the physical wall offset inward, iterated to
  a fixed point with the direct MOC march (self-consistent analysis mode).

References: White, "Viscous Fluid Flow" 3rd ed. Ch. 7-8; Hopkins & Inouye
AIAA J. 9(6):993 (1971); Sivells AEDC-TR-78-63 (1978).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .thermo import Gas

__all__ = ["FlowConditions", "BLResult", "shape_factor", "cf_van_driest_ii",
           "solve_bl", "edge_from_wallpoints", "displaced_contour",
           "bl_correct_design", "selfconsistent_bl"]


@dataclass
class FlowConditions:
    """Dimensional reservoir/wall conditions."""
    p0: float = 1.0e6          # Pa
    T0: float = 300.0          # K
    R: float = 287.05          # J/(kg K)
    r_t: float = 0.02          # throat radius, m
    Tw: float | None = None    # wall temperature, K; None = adiabatic
    r_rec: float = 0.9         # turbulent recovery factor
    mu_ref: float = 1.716e-5   # Sutherland reference viscosity, Pa s
    T_ref: float = 273.15      # K
    S_mu: float = 110.4        # K

    def mu(self, T):
        T = np.asarray(T, dtype=float)
        return (self.mu_ref * (T / self.T_ref) ** 1.5
                * (self.T_ref + self.S_mu) / (T + self.S_mu))


@dataclass
class BLResult:
    s: np.ndarray              # wall arc length, units of r_t
    x: np.ndarray
    r: np.ndarray
    Me: np.ndarray
    theta_mom: np.ndarray      # momentum thickness, units of r_t
    delta_star: np.ndarray     # displacement thickness, units of r_t
    H: np.ndarray
    cf: np.ndarray
    Re_theta: np.ndarray
    dcf_thrust: float = 0.0    # thrust-coefficient decrement estimate
    conditions: FlowConditions = field(default_factory=FlowConditions)


def shape_factor(gas: Gas, Me, Tw_over_Te=None, r_rec: float = 0.9,
                 n_exp: float = 7.0, n_quad: int = 400):
    """H = delta*/theta from 1/7-power + Crocco-Busemann quadrature.
    Vectorized over Me. Tw_over_Te=None means adiabatic wall."""
    Me = np.atleast_1d(np.asarray(Me, dtype=float))
    m = r_rec * 0.5 * gas.gm1 * Me ** 2
    Taw_Te = 1.0 + m
    TwTe = Taw_Te if Tw_over_Te is None else np.broadcast_to(
        np.asarray(Tw_over_Te, dtype=float), Me.shape)
    # substitute eta = t^n so u/ue = t is smooth (removes the eta^(1/n-1)
    # derivative singularity at the wall from the trapezoid error)
    t = np.linspace(0.0, 1.0, n_quad)[None, :]
    w = n_exp * t ** (n_exp - 1.0)              # d(eta)/dt
    uu = t
    T_Te = (TwTe[:, None] + (Taw_Te - TwTe)[:, None] * uu
            - (Taw_Te - 1.0)[:, None] * uu ** 2)
    rho_ratio_u = uu / T_Te                     # (rho u)/(rho_e u_e)
    dstar = np.trapezoid((1.0 - rho_ratio_u) * w, t, axis=1)
    theta = np.trapezoid(rho_ratio_u * (1.0 - uu) * w, t, axis=1)
    H = dstar / theta
    return H if H.size > 1 else float(H[0])


def cf_van_driest_ii(gas: Gas, Re_theta, Me, Te, Tw=None, r_rec: float = 0.9,
                     cond: FlowConditions | None = None):
    """Van Driest II skin friction (Hopkins-Inouye form). Vectorized."""
    cond = cond or FlowConditions()
    Re_theta = np.maximum(np.asarray(Re_theta, dtype=float), 50.0)
    Me = np.asarray(Me, dtype=float)
    Te = np.asarray(Te, dtype=float)
    m = r_rec * 0.5 * gas.gm1 * Me ** 2
    Taw = Te * (1.0 + m)
    Tw = Taw if Tw is None else np.broadcast_to(np.asarray(Tw, float), Me.shape)
    F = Tw / Te
    m_safe = np.maximum(m, 1e-12)
    A = np.sqrt(m_safe / F)
    B = (1.0 + m - F) / F
    den = np.sqrt(4.0 * A ** 2 + B ** 2)
    alpha = (2.0 * A ** 2 - B) / den
    beta = B / den
    Fc = m_safe / (np.arcsin(np.clip(alpha, -1, 1))
                   + np.arcsin(np.clip(beta, -1, 1))) ** 2
    Fc = np.where(m < 1e-8, 1.0, Fc)            # incompressible limit
    F_theta = cond.mu(Te) / cond.mu(Tw)
    lg = np.log10(np.maximum(F_theta * Re_theta, 50.0))
    cf_inc = 1.0 / (17.08 * lg ** 2 + 25.11 * lg + 6.012)
    return cf_inc / Fc


def edge_from_wallpoints(gas: Gas, wall_points):
    """(s, x, r, Me, theta_w) arrays from a list of FlowPoint wall states."""
    x = np.array([p.x for p in wall_points])
    r = np.array([p.r for p in wall_points])
    Me = np.array([p.M(gas) for p in wall_points])
    th = np.array([p.theta for p in wall_points])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(r)))])
    return s, x, r, Me, th


def solve_bl(gas: Gas, cond: FlowConditions, s, x, r_w, Me_w, theta_w,
             Re_theta0: float = 100.0) -> BLResult:
    """Integrate the momentum integral along the wall. All lengths in r_t."""
    s = np.asarray(s, float)
    Me_w = np.maximum(np.asarray(Me_w, float), 1.0 + 1e-6)
    Te = cond.T0 * np.asarray(gas.T_ratio(Me_w))
    pe = cond.p0 * np.asarray(gas.p_ratio(Me_w))
    rho_e = pe / (cond.R * Te)
    ue = Me_w * np.sqrt(gas.gamma * cond.R * Te)
    mu_e = cond.mu(Te)
    Tw = cond.Tw
    TwTe = None if Tw is None else Tw / Te
    H = np.atleast_1d(shape_factor(gas, Me_w, TwTe, cond.r_rec))
    due = np.gradient(ue, s * cond.r_t)
    drw = np.gradient(r_w, s)

    def interp(arr):
        return lambda sq: np.interp(sq, s, arr)

    f_ue, f_due, f_Me, f_Te, f_rhoe, f_mue = (interp(ue), interp(due),
                                              interp(Me_w), interp(Te),
                                              interp(rho_e), interp(mu_e))
    f_H = interp(H)
    f_rw = interp(np.asarray(r_w, float))
    f_drw = interp(drw)

    theta0 = Re_theta0 * mu_e[0] / (rho_e[0] * ue[0]) / cond.r_t

    def rhs(sq, y):
        th = max(y[0], 1e-12)
        Re_t = f_rhoe(sq) * f_ue(sq) * th * cond.r_t / f_mue(sq)
        Tw_loc = None if Tw is None else Tw
        cf = float(cf_van_driest_ii(gas, Re_t, f_Me(sq), f_Te(sq), Tw_loc,
                                    cond.r_rec, cond))
        Hq = float(f_H(sq))
        term = ((2.0 + Hq - f_Me(sq) ** 2) * f_due(sq) / f_ue(sq) * cond.r_t
                + f_drw(sq) / max(f_rw(sq), 1e-9))
        return [0.5 * cf - th * term]

    sol = solve_ivp(rhs, (s[0], s[-1]), [theta0], t_eval=s, method="RK45",
                    rtol=1e-8, atol=1e-14, max_step=max((s[-1] - s[0]) / 50, 1e-3))
    if not sol.success:
        raise RuntimeError(f"BL integration failed: {sol.message}")
    th = sol.y[0]
    Re_theta = rho_e * ue * th * cond.r_t / mu_e
    cf = np.array([
        float(cf_van_driest_ii(gas, Re_theta[i], Me_w[i], Te[i], Tw,
                               cond.r_rec, cond)) for i in range(len(s))])
    dstar = H * th
    # thrust decrement: exit-plane momentum deficit of the annular BL
    r_dim = np.asarray(r_w, float)[-1] * cond.r_t
    dF = 2.0 * math.pi * r_dim * rho_e[-1] * ue[-1] ** 2 * th[-1] * cond.r_t \
        * math.cos(float(np.asarray(theta_w, float)[-1]))
    dcf = dF / (cond.p0 * math.pi * cond.r_t ** 2)
    return BLResult(s=s, x=np.asarray(x, float), r=np.asarray(r_w, float),
                    Me=Me_w, theta_mom=th, delta_star=dstar, H=H, cf=cf,
                    Re_theta=Re_theta, dcf_thrust=float(dcf), conditions=cond)


def displaced_contour(x, r, theta_w, delta_star, outward: bool = True):
    """Offset a wall polyline by delta* along the local normal."""
    sign = 1.0 if outward else -1.0
    x = np.asarray(x, float)
    r = np.asarray(r, float)
    th = np.asarray(theta_w, float)
    ds = np.asarray(delta_star, float)
    return (x - sign * ds * np.sin(th), r + sign * ds * np.cos(th))


def bl_correct_design(gas: Gas, cond: FlowConditions, wall_points) -> dict:
    """Design-mode (one-shot Sivells) correction: the physical wall is the
    inviscid design contour displaced outward by delta*."""
    s, x, r, Me, th = edge_from_wallpoints(gas, wall_points)
    blr = solve_bl(gas, cond, s, x, r, Me, th)
    xp, rp = displaced_contour(x, r, th, blr.delta_star, outward=True)
    return {"bl": blr, "x_phys": xp, "r_phys": rp,
            "x_inviscid": x, "r_inviscid": r}


def selfconsistent_bl(gas: Gas, cond: FlowConditions, x_phys, r_phys,
                      x_end: float | None = None, Rc: float = 2.0,
                      n_line: int = 35, n_iter: int = 8, relax: float = 0.6,
                      tol: float = 1e-5) -> dict:
    """Self-consistent analysis-mode iteration on a PHYSICAL wall:
    effective inviscid contour = physical wall - delta* (inward offset),
    re-marched with the direct MOC until delta* converges.

    Returns dict with the converged BLResult, effective contour, direct-march
    result, and the per-iteration delta* change history.
    """
    from .axisym import march_direct

    x_phys = np.asarray(x_phys, float)
    r_phys = np.asarray(r_phys, float)
    if x_end is None:
        x_end = float(x_phys[-1])
    dstar = np.zeros_like(x_phys)
    th_w = np.arctan(np.gradient(r_phys, x_phys))
    history = []
    blr = None
    dm = None
    for _ in range(n_iter):
        xe, re = displaced_contour(x_phys, r_phys, th_w, dstar, outward=False)
        drdx = np.gradient(re, xe)

        def wallf(xq):
            return (float(np.interp(xq, xe, re)),
                    float(np.interp(xq, xe, drdx)))
        dm = march_direct(gas, wallf, x_end=x_end * 0.999, Rc=Rc,
                          n_line=n_line)
        s, xw, rw, Me, thw = edge_from_wallpoints(gas, dm.wall_points)
        blr = solve_bl(gas, cond, s, xw, rw, Me, thw)
        ds_new = np.interp(x_phys, xw, blr.delta_star)
        change = float(np.max(np.abs(ds_new - dstar)))
        history.append(change)
        dstar = (1.0 - relax) * dstar + relax * ds_new
        if change < tol:
            break
    return {"bl": blr, "delta_star_on_phys": dstar, "march": dm,
            "x_eff": x_phys - dstar * np.sin(th_w),
            "r_eff": r_phys - dstar * np.cos(th_w),
            "history": history}
