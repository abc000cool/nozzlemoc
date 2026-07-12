"""Post-processing: Richardson extrapolation and MOC-vs-SU2 comparison."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["richardson", "read_su2_surface_csv", "compare_wall_pressure"]


def richardson(f_fine: float, f_med: float, f_coarse: float,
               r: float = 2.0, Fs: float = 1.25) -> dict:
    """Richardson extrapolation / GCI from three uniformly-refined solutions
    (refinement ratio r, fine-to-coarse ordering f_fine on the FINEST mesh).

    Returns observed order p, extrapolated value, and fine-grid GCI
    (Roache's grid convergence index with safety factor Fs).
    """
    e21 = f_med - f_fine
    e32 = f_coarse - f_med
    if e21 == 0.0 or e32 == 0.0 or (e32 / e21) <= 0.0:
        return {"p": float("nan"), "f_exact": f_fine, "gci_fine": 0.0,
                "monotone": False}
    p = math.log(e32 / e21) / math.log(r)
    f_exact = f_fine - e21 / (r ** p - 1.0)
    gci = Fs * abs(e21 / f_fine) / (r ** p - 1.0) if f_fine != 0 else float("nan")
    return {"p": p, "f_exact": f_exact, "gci_fine": gci, "monotone": True}


def read_su2_surface_csv(path) -> pd.DataFrame:
    """Read SU2 surface_flow.csv robustly (strips quotes, normalizes names)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().strip('"').lower() for c in df.columns]
    return df


def compare_wall_pressure(moc_x, moc_p_over_p0, su2_df: pd.DataFrame,
                          p0: float, scale: float = 1.0,
                          gamma: float = 1.4) -> dict:
    """Interpolate SU2 wall pressure onto MOC stations and report errors.

    Parameters
    ----------
    moc_x : MOC wall stations (nondimensional, r_t units).
    moc_p_over_p0 : MOC wall pressure ratio.
    su2_df : dataframe from read_su2_surface_csv (wall marker rows).
    p0 : stagnation pressure used in the SU2 run [Pa].
    scale : r_t in meters (converts MOC x to mesh coordinates).
    gamma : used to reconstruct pressure from conservative variables when
        the CSV lacks a primitive pressure column.
    """
    xcol = "x"
    d = su2_df.sort_values(xcol)
    pcol = next((c for c in d.columns if c in ("pressure", "p")), None)
    if pcol is not None:
        p_su2 = d[pcol].to_numpy() / p0
    elif {"density", "momentum_x", "momentum_y", "energy"} <= set(d.columns):
        rho = d["density"].to_numpy()
        ke = 0.5 * (d["momentum_x"].to_numpy() ** 2
                    + d["momentum_y"].to_numpy() ** 2) / rho
        p_su2 = (gamma - 1.0) * (d["energy"].to_numpy() - ke) / p0
    else:
        raise ValueError(f"no pressure data in {list(su2_df.columns)}")
    x_su2 = d[xcol].to_numpy() / scale
    moc_x = np.asarray(moc_x, float)
    moc_p = np.asarray(moc_p_over_p0, float)
    lo = max(x_su2.min(), moc_x.min())
    hi = min(x_su2.max(), moc_x.max())
    mask = (moc_x >= lo) & (moc_x <= hi)
    p_interp = np.interp(moc_x[mask], x_su2, p_su2)
    err = (p_interp - moc_p[mask]) / moc_p[mask]
    return {
        "n_pts": int(mask.sum()),
        "rel_rms": float(np.sqrt(np.mean(err ** 2))),
        "rel_max": float(np.max(np.abs(err))),
        "x": moc_x[mask], "p_moc": moc_p[mask], "p_su2": p_interp,
    }
