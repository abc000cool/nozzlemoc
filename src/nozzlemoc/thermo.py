"""Isentropic gas dynamics and Prandtl-Meyer relations.

References:
    Anderson, "Modern Compressible Flow", 4th ed., Ch. 4-5, 11.
    Zucrow & Hoffman, "Gas Dynamics" Vol. 1 Ch. 4, Vol. 2 Ch. 16.

Velocity nondimensionalization: V_bar = V / a*, where a* is the critical
(sonic) speed. The adiabatic energy equation then reads

    a_bar^2 = (gamma+1)/2 - (gamma-1)/2 * V_bar^2 ,

with a_bar = a/a*, so M = V_bar / a_bar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["Gas"]


@dataclass(frozen=True)
class Gas:
    """Calorically perfect gas. All methods accept scalars or numpy arrays."""

    gamma: float = 1.4

    # ---------------------------------------------------------------- basics
    @property
    def gm1(self) -> float:
        return self.gamma - 1.0

    @property
    def gp1(self) -> float:
        return self.gamma + 1.0

    @property
    def nu_max(self) -> float:
        """Maximum Prandtl-Meyer angle nu(M -> inf), radians."""
        return (math.sqrt(self.gp1 / self.gm1) - 1.0) * math.pi / 2.0

    @property
    def p0_bar(self) -> float:
        """Stagnation pressure in units of rho0 * a*^2."""
        return self.gp1 / (2.0 * self.gamma)

    @property
    def rho_star(self) -> float:
        """Critical density rho*/rho0."""
        return (2.0 / self.gp1) ** (1.0 / self.gm1)

    # ------------------------------------------------------- speed <-> Mach
    def V_from_M(self, M):
        """V/a* from Mach number."""
        M = np.asarray(M, dtype=float)
        return M * np.sqrt(self.gp1 / (2.0 + self.gm1 * M * M))

    def a2_bar(self, V2):
        """(a/a*)^2 from (V/a*)^2 via adiabatic energy equation."""
        return 0.5 * self.gp1 - 0.5 * self.gm1 * np.asarray(V2, dtype=float)

    def M_from_uv(self, u, v):
        """Mach number from nondimensional velocity components."""
        V2 = np.asarray(u) ** 2 + np.asarray(v) ** 2
        return np.sqrt(V2 / self.a2_bar(V2))

    # ------------------------------------------------------------ P-M / mu
    def prandtl_meyer(self, M):
        """Prandtl-Meyer function nu(M), radians. Requires M >= 1."""
        M = np.asarray(M, dtype=float)
        s = np.sqrt(np.maximum(M * M - 1.0, 0.0))
        k = math.sqrt(self.gp1 / self.gm1)
        return k * np.arctan(s / k) - np.arctan(s)

    def d_nu_dM(self, M):
        """Derivative of the Prandtl-Meyer function w.r.t. M."""
        M = np.asarray(M, dtype=float)
        return np.sqrt(M * M - 1.0) / (M * (1.0 + 0.5 * self.gm1 * M * M))

    def inv_prandtl_meyer(self, nu, tol: float = 1e-13, maxit: int = 60):
        """Invert nu(M) = nu for M >= 1 by safeguarded Newton iteration."""
        nu_arr = np.atleast_1d(np.asarray(nu, dtype=float))
        if np.any(nu_arr < -1e-12) or np.any(nu_arr >= self.nu_max):
            raise ValueError("Prandtl-Meyer angle out of range [0, nu_max)")
        # Initial guess: Hall's inversion approximation on the normalized angle
        y = (np.maximum(nu_arr, 0.0) / self.nu_max) ** (2.0 / 3.0)
        A, B, C = 1.3604, 0.0962, -0.5127
        D, E = -0.6722, -0.3278
        M = (1.0 + A * y + B * y * y + C * y ** 3) / (1.0 + D * y + E * y * y)
        M = np.maximum(M, 1.0 + 1e-12)
        for _ in range(maxit):
            f = self.prandtl_meyer(M) - nu_arr
            df = self.d_nu_dM(M)
            step = np.where(df > 0.0, f / np.where(df > 0.0, df, 1.0), 0.0)
            M_new = np.maximum(M - step, 1.0 + 1e-14)
            if np.all(np.abs(M_new - M) < tol * np.maximum(M, 1.0)):
                M = M_new
                break
            M = M_new
        return M if np.ndim(nu) else float(M[0])

    def mach_angle(self, M):
        """Mach angle mu = asin(1/M), radians."""
        return np.arcsin(1.0 / np.asarray(M, dtype=float))

    # -------------------------------------------------------- isentropic 1D
    def T_ratio(self, M):
        """T/T0."""
        M = np.asarray(M, dtype=float)
        return 1.0 / (1.0 + 0.5 * self.gm1 * M * M)

    def p_ratio(self, M):
        """p/p0."""
        return self.T_ratio(M) ** (self.gamma / self.gm1)

    def rho_ratio(self, M):
        """rho/rho0."""
        return self.T_ratio(M) ** (1.0 / self.gm1)

    def rho_bar_from_V(self, u, v=0.0):
        """rho/rho0 from nondimensional velocity components."""
        V2 = np.asarray(u) ** 2 + np.asarray(v) ** 2
        return np.maximum(1.0 - self.gm1 / self.gp1 * V2, 0.0) ** (1.0 / self.gm1)

    def p_bar_from_V(self, u, v=0.0):
        """p in units of rho0*a*^2 from nondimensional velocity components."""
        return self.p0_bar * self.rho_bar_from_V(u, v) ** self.gamma

    def area_ratio(self, M):
        """A/A* from Mach number (quasi-1D)."""
        M = np.asarray(M, dtype=float)
        t = (2.0 / self.gp1) * (1.0 + 0.5 * self.gm1 * M * M)
        return (1.0 / M) * t ** (0.5 * self.gp1 / self.gm1)

    def mach_from_area_ratio(self, ar: float, supersonic: bool = True,
                             tol: float = 1e-13, maxit: int = 100) -> float:
        """Invert A/A* for the supersonic (or subsonic) branch by bisection."""
        if ar < 1.0:
            raise ValueError("area ratio must be >= 1")
        if ar == 1.0:
            return 1.0
        lo, hi = (1.0 + 1e-12, 100.0) if supersonic else (1e-8, 1.0 - 1e-12)
        f = lambda M: self.area_ratio(M) - ar
        flo = f(lo)
        for _ in range(maxit):
            mid = 0.5 * (lo + hi)
            fm = f(mid)
            if abs(fm) < tol or (hi - lo) < tol:
                return float(mid)
            if (fm > 0.0) == (flo > 0.0):
                lo, flo = mid, fm
            else:
                hi = mid
        return float(0.5 * (lo + hi))

    # ------------------------------------------------------- 1D performance
    def cf_vacuum_1d(self, Me: float) -> float:
        """Quasi-1D vacuum thrust coefficient C_F = F/(p0 A*) at exit Mach Me."""
        pe_p0 = float(self.p_ratio(Me))
        g = self.gamma
        term = (2.0 * g * g / self.gm1) * (2.0 / self.gp1) ** (self.gp1 / self.gm1)
        cf_mom = math.sqrt(term * (1.0 - pe_p0 ** (self.gm1 / g)))
        return cf_mom + pe_p0 * float(self.area_ratio(Me))
