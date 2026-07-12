"""Parametric nozzle contour families.

* Rao thrust-optimized parabola (TOP) approximation: circular throat arcs
  (1.5 r_t entrant, 0.382 r_t exit-side) + quadratic-Bezier "parabola" from
  the tangent point N to the exit lip E, per Rao (1960) / Huzel & Huang
  Ch. 4. The initial and exit parabola angles (theta_n, theta_e) come from an
  APPROXIMATE digitization of the classical Rao charts (Huzel & Huang
  Fig. 4-16); both are user-overridable, and actual performance is always
  computed by direct MOC analysis (axisym.march_direct), so chart error only
  perturbs the family parametrization, not the reported physics.

* Conical nozzle: throat arc + straight cone (reference family).

* TIC: obtained by truncating axisym.design_ideal results (see
  AxiIdealResult.truncate).

* rao_optimum_moc: the full Rao (1958) calculus-of-variations contour
  (control-surface method) -- SCAFFOLD ONLY, see docstring for the
  implementation plan. doi:10.2514/8.7324.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["rao_top_contour", "conical_contour", "rao_top_angles",
           "rao_optimum_moc", "BellContour"]


# Approximate digitization of Rao's optimum-bell initial/exit angle charts
# (Huzel & Huang, "Modern Engineering for Design of Liquid-Propellant Rocket
# Engines", Fig. 4-16). Rows: area ratio; columns: bell fraction.
_EPS_TAB = np.array([4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0])
_FRAC_TAB = np.array([0.60, 0.70, 0.80, 0.90, 1.00])
_THETA_N = np.array([   # degrees
    [26.0, 24.0, 22.0, 20.5, 19.0],
    [26.5, 24.5, 22.5, 21.0, 19.5],
    [28.5, 26.5, 24.5, 23.0, 21.5],
    [30.5, 28.5, 26.5, 25.0, 23.5],
    [31.5, 29.5, 27.5, 26.0, 24.5],
    [32.5, 30.5, 28.5, 27.0, 25.5],
    [33.0, 31.0, 29.0, 27.5, 26.0],
])
_THETA_E = np.array([   # degrees
    [20.0, 17.0, 14.5, 12.5, 11.0],
    [20.5, 17.5, 15.0, 13.0, 11.5],
    [18.5, 15.5, 13.0, 11.0,  9.5],
    [16.5, 14.0, 11.5,  9.5,  8.0],
    [15.5, 13.0, 10.5,  8.5,  7.0],
    [14.5, 12.5, 10.0,  8.0,  6.5],
    [14.0, 12.0,  9.5,  7.5,  6.0],
])


def _bilinear(table, eps, frac):
    i = np.clip(np.searchsorted(_EPS_TAB, eps) - 1, 0, len(_EPS_TAB) - 2)
    j = np.clip(np.searchsorted(_FRAC_TAB, frac) - 1, 0, len(_FRAC_TAB) - 2)
    t = (eps - _EPS_TAB[i]) / (_EPS_TAB[i + 1] - _EPS_TAB[i])
    s = (frac - _FRAC_TAB[j]) / (_FRAC_TAB[j + 1] - _FRAC_TAB[j])
    t, s = np.clip(t, 0.0, 1.0), np.clip(s, 0.0, 1.0)
    return ((1 - t) * (1 - s) * table[i, j] + t * (1 - s) * table[i + 1, j]
            + (1 - t) * s * table[i, j + 1] + t * s * table[i + 1, j + 1])


def rao_top_angles(eps: float, frac: float = 0.8):
    """(theta_n, theta_e) in radians from the approximate Rao charts."""
    tn = float(_bilinear(_THETA_N, eps, frac))
    te = float(_bilinear(_THETA_E, eps, frac))
    return math.radians(tn), math.radians(te)


@dataclass
class BellContour:
    """A wall contour r(x) (units of r_t) with analytic slope."""
    x: np.ndarray
    r: np.ndarray
    theta_n: float = 0.0
    theta_e: float = 0.0
    eps: float = 0.0
    length: float = 0.0

    def wall_fn(self):
        xs, rs = self.x, self.r
        drdx = np.gradient(rs, xs)

        def wallf(xq):
            return (float(np.interp(xq, xs, rs)),
                    float(np.interp(xq, xs, drdx)))
        return wallf


def rao_top_contour(eps: float, frac: float = 0.8,
                    theta_n: float | None = None,
                    theta_e: float | None = None,
                    n_pts: int = 400, Rc_throat: float = 0.382) -> BellContour:
    """Rao TOP (parabolic bell) wall contour, r_t = 1.

    Geometry (Huzel & Huang Ch. 4):
      exit-side throat arc: radius Rc_throat (Rao standard: 0.382 r_t), from
      the throat to the tangency point N at wall angle theta_n;
      quadratic Bezier from N (slope tan theta_n) to E (slope tan theta_e) at
      (L_bell, sqrt(eps)), L_bell = frac * (sqrt(eps)-1)/tan(15 deg).

    Note for MOC analysis: Sauer's transonic startline degrades for throat
    arcs tighter than ~1 r_t, so atlas analyses use Rc_throat = 1.0 (a
    relaxed-arc TOP variant) -- documented in docs/DERIVATIONS.md.
    """
    if theta_n is None or theta_e is None:
        tn, te = rao_top_angles(eps, frac)
        theta_n = tn if theta_n is None else theta_n
        theta_e = te if theta_e is None else theta_e
    r_e = math.sqrt(eps)
    L = frac * (r_e - 1.0) / math.tan(math.radians(15.0))
    # throat exit-side arc, center (0, 1 + Ra): point = center + Ra*(sin a,
    # -cos a) with a measured from the downward vertical; wall slope = tan(a)
    Ra = Rc_throat
    a = np.linspace(0.0, theta_n, max(n_pts // 8, 12))
    xa = Ra * np.sin(a)
    ra = 1.0 + Ra * (1.0 - np.cos(a))
    xN, rN = float(xa[-1]), float(ra[-1])
    xE, rE = L, r_e
    # quadratic Bezier control point: intersection of tangents at N and E
    tN, tE = math.tan(theta_n), math.tan(theta_e)
    if abs(tN - tE) < 1e-12:
        raise ValueError("theta_n must exceed theta_e")
    xC = (rE - rN + tN * xN - tE * xE) / (tN - tE)
    rC = rN + tN * (xC - xN)
    t = np.linspace(0.0, 1.0, n_pts)
    xb = (1 - t) ** 2 * xN + 2 * (1 - t) * t * xC + t ** 2 * xE
    rb = (1 - t) ** 2 * rN + 2 * (1 - t) * t * rC + t ** 2 * rE
    x = np.concatenate([xa[:-1], xb])
    r = np.concatenate([ra[:-1], rb])
    return BellContour(x=x, r=r, theta_n=theta_n, theta_e=theta_e,
                       eps=eps, length=L)


def conical_contour(eps: float, half_angle_deg: float = 15.0,
                    Rc: float = 0.382, n_pts: int = 200) -> BellContour:
    """Conical nozzle: throat arc of radius Rc then a straight cone."""
    th = math.radians(half_angle_deg)
    r_e = math.sqrt(eps)
    a = np.linspace(0.0, th, max(n_pts // 8, 8))
    xa = Rc * np.sin(a)
    ra = 1.0 + Rc * (1.0 - np.cos(a))
    xN, rN = float(xa[-1]), float(ra[-1])
    L = xN + (r_e - rN) / math.tan(th)
    xc = np.linspace(xN, L, n_pts)
    rc = rN + math.tan(th) * (xc - xN)
    x = np.concatenate([xa[:-1], xc])
    r = np.concatenate([ra[:-1], rc])
    return BellContour(x=x, r=r, theta_n=th, theta_e=th, eps=eps, length=L)


def rao_optimum_moc(*args, **kwargs):
    """Full Rao (1958) maximum-thrust contour -- NOT YET IMPLEMENTED.

    Implementation plan (stretch goal, see RESEARCH_GUIDE.md week 9-11):

    1. Kernel: compute the sharp/arc throat expansion kernel with the
       axisymmetric MOC (reuse axisym._march_sharp_corner machinery), giving
       flow on and below the last kernel characteristic.
    2. Control surface: for a chosen exit-lip point E, the terminal
       right-running characteristic C-* from the axis point D to E must
       satisfy Rao's transversality conditions derived from maximizing
       F = INT (p + rho u^2) dA at fixed mass flow and length via Lagrange
       multipliers (Rao 1958, doi:10.2514/8.7324):

           rho V^2 sin(theta) cos(theta + mu) = const   along C-*
           mass flow across C-* equals the throat mass flow.

       Combined with the compatibility relation along C-*, these determine
       (M, theta) distributions on the control surface for a given (D, E).
    3. Wall reconstruction: march the MOC in REVERSE (right-to-left) from
       C-* back toward the kernel; the wall is the streamline through the
       kernel attachment point B. Iterate the choice of D until the
       streamline closes onto the kernel smoothly.
    4. Validate against NASA RP-1104 parametric Rao-optimum curves
       (gamma = 1.2) and against the TOP approximation (angles within
       ~1 degree, C_F within ~0.2%).
    """
    raise NotImplementedError(
        "Full Rao control-surface optimum is a scaffolded stretch goal; "
        "see the docstring for the implementation plan and use "
        "rao_top_contour (TOP approximation) in the meantime.")
