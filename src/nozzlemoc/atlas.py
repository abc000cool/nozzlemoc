"""Pareto atlas generation: sweep contour families across design space.

For each (family, Me, gamma, truncation/bell-fraction) the atlas records
length, exit radius, vacuum C_F, exit uniformity, achieved wall-exit Mach,
divergence efficiency (C_F relative to quasi-1D at the same area ratio), and
optionally boundary-layer displacement at the lip. MOC runs in seconds per
design, which is what makes this sweep (and the Sobol study built on it)
affordable -- the core argument of the paper.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .thermo import Gas
from .axisym import design_ideal, design_mln_sharp, march_direct
from .contours import rao_top_contour
from .performance import cf_axisym

__all__ = ["atlas_axisym", "pareto_front", "top_performance"]


def top_performance(gas: Gas, eps: float, frac: float = 0.8,
                    n_line: int = 35, Rc_throat: float = 1.0,
                    M_ivl: float = 1.08) -> dict:
    """Direct-MOC analysis of a Rao-TOP bell: returns C_F and exit metrics.

    The Rao-standard throat arc (0.382 r_t) is tighter than Sauer's
    transonic-startline validity limit (~1 r_t), so the analyzed geometry is
    a RELAXED-ARC TOP variant (Rc_throat = 1.0 by default), with the Sauer
    IVL taken on the arc itself. Documented in docs/DERIVATIONS.md.
    """
    bell = rao_top_contour(eps, frac, Rc_throat=Rc_throat)
    wallf = bell.wall_fn()
    res = march_direct(gas, wallf, x_end=float(bell.x[-1]) * 0.995,
                       Rc=Rc_throat, n_line=n_line, M_ivl=M_ivl)
    cf = cf_axisym(gas, res.lines[-1])
    from .performance import exit_uniformity
    em = exit_uniformity(gas, res.lines[-1])
    return {"cf": cf, "length": float(bell.x[-1]),
            "exit_radius": float(bell.r[-1]), "exit_metrics": em,
            "march": res, "contour": bell}


def atlas_axisym(Me_list=(2.0, 2.5, 3.0, 3.5, 4.0), gammas=(1.4,),
                 truncations=(0.4, 0.55, 0.7, 0.85, 1.0),
                 n_mln: int = 60, n_axis_ideal: int = 280,
                 include_top: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Generate the axisymmetric contour atlas. Returns a tidy DataFrame."""
    rows = []
    for gamma in gammas:
        gas = Gas(gamma)
        for Me in Me_list:
            eps_1d = float(gas.area_ratio(Me))
            cf_1d = gas.cf_vacuum_1d(Me)
            t0 = time.perf_counter()
            # --- sharp-corner MLN
            try:
                mln = design_mln_sharp(gas, Me, n=n_mln)
                rows.append(dict(
                    family="MLN-sharp", gamma=gamma, Me_design=Me,
                    Me_achieved=mln.Me_achieved,
                    stability_limited=mln.hit_stability_limit,
                    truncation=1.0, length=mln.length,
                    exit_radius=mln.exit_radius, eps_geom=mln.exit_radius ** 2,
                    cf_vac=mln.cf_vacuum, cf_1d_same_eps=cf_1d,
                    eta_div=mln.cf_vacuum / cf_1d,
                    exit_M_rms=mln.exit_metrics["M_rel_rms"],
                    theta_max_deg=math.degrees(mln.theta_max),
                    theta_max_planar_deg=math.degrees(mln.theta_max_planar),
                    wall_time_s=time.perf_counter() - t0))
            except Exception as e:                      # pragma: no cover
                if verbose:
                    print(f"[atlas] MLN gamma={gamma} Me={Me} failed: {e}")
            # --- ideal contour + TIC truncations
            t0 = time.perf_counter()
            try:
                ideal = design_ideal(gas, Me, n_axis=n_axis_ideal)
                for tr in truncations:
                    xt, rt_, cf_t, Me_wall = ideal.truncate(tr)
                    cf1d_t = gas.cf_vacuum_1d(
                        float(gas.mach_from_area_ratio(
                            max(float(rt_[-1]) ** 2, 1.0 + 1e-9))))
                    rows.append(dict(
                        family="TIC" if tr < 1.0 else "Ideal",
                        gamma=gamma, Me_design=Me, truncation=tr,
                        length=float(xt[-1]), exit_radius=float(rt_[-1]),
                        eps_geom=float(rt_[-1]) ** 2,
                        cf_vac=cf_t, cf_1d_same_eps=cf1d_t,
                        eta_div=cf_t / cf1d_t,
                        exit_M_rms=(ideal.exit_metrics["M_rel_rms"]
                                    if tr == 1.0 else np.nan),
                        theta_max_deg=math.degrees(
                            float(np.max(ideal.wall_theta))),
                        theta_max_planar_deg=np.nan,
                        wall_time_s=time.perf_counter() - t0))
            except Exception as e:                      # pragma: no cover
                if verbose:
                    print(f"[atlas] ideal gamma={gamma} Me={Me} failed: {e}")
            # --- Rao TOP (analysis of prescribed bell)
            if include_top:
                t0 = time.perf_counter()
                try:
                    top = top_performance(gas, eps_1d, frac=0.8)
                    rows.append(dict(
                        family="RaoTOP80", gamma=gamma, Me_design=Me,
                        truncation=0.8, length=top["length"],
                        exit_radius=top["exit_radius"],
                        eps_geom=top["exit_radius"] ** 2,
                        cf_vac=top["cf"], cf_1d_same_eps=cf_1d,
                        eta_div=top["cf"] / cf_1d,
                        exit_M_rms=top["exit_metrics"]["M_rel_rms"],
                        theta_max_deg=math.degrees(top["contour"].theta_n),
                        theta_max_planar_deg=np.nan,
                        wall_time_s=time.perf_counter() - t0))
                except Exception as e:                  # pragma: no cover
                    if verbose:
                        print(f"[atlas] TOP gamma={gamma} Me={Me} failed: {e}")
            if verbose:
                print(f"[atlas] gamma={gamma} Me={Me} done")
    return pd.DataFrame(rows)


def pareto_front(df: pd.DataFrame, x: str = "length", y: str = "cf_vac",
                 minimize_x: bool = True, maximize_y: bool = True) -> pd.DataFrame:
    """Non-dominated subset of the atlas in the (x, y) plane."""
    d = df.dropna(subset=[x, y]).copy()
    xs = d[x].to_numpy() * (1.0 if minimize_x else -1.0)
    ys = d[y].to_numpy() * (-1.0 if maximize_y else 1.0)
    keep = []
    for i in range(len(d)):
        dominated = np.any((xs <= xs[i]) & (ys <= ys[i])
                           & ((xs < xs[i]) | (ys < ys[i])))
        if not dominated:
            keep.append(i)
    return d.iloc[keep].sort_values(x)
