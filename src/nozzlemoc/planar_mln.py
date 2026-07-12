"""Planar minimum-length nozzle (MLN) design by the method of characteristics.

Anderson, "Modern Compressible Flow", 4th ed., Ch. 11 (sharp-corner MLN):
a centered Prandtl-Meyer fan at the throat corner turns the sonic flow
through theta_max = nu(M_e)/2 (the planar half-turning theorem); the wall
downstream cancels each reflected wave, producing uniform exit flow.

In planar irrotational flow the Riemann invariants
    K_minus = theta + nu   (constant along right-running C-)
    K_plus  = theta - nu   (constant along left-running  C+)
are exact, so flow states at every mesh node are algebraic; only node
POSITIONS require the averaged-slope predictor-corrector.

Verifiable properties (see tests):
    * exit-to-throat height ratio equals A_e/A* (2.4030 for M_e = 2.4)
    * exit Mach on the terminal characteristic equals M_e exactly
    * wall angle decreases monotonically from theta_max to 0
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .thermo import Gas
from .unit_process import FlowPoint, _intersect

__all__ = ["PlanarMLN", "design_planar_mln"]


@dataclass
class _Node:
    x: float
    y: float
    theta: float
    nu: float
    M: float
    mu: float

    def flowpoint(self, gas: Gas) -> FlowPoint:
        V = float(gas.V_from_M(self.M))
        return FlowPoint(self.x, self.y, V * math.cos(self.theta),
                         V * math.sin(self.theta))


@dataclass
class PlanarMLN:
    gas: Gas
    Me: float
    n: int
    theta_max: float                      # radians
    wall_x: np.ndarray = field(default=None)
    wall_y: np.ndarray = field(default=None)
    wall_theta: np.ndarray = field(default=None)
    lines: list = field(default_factory=list)   # list[list[_Node]] C+ lines
    fan_trails: list = field(default_factory=list)  # C- char polylines

    @property
    def exit_height(self) -> float:
        return float(self.wall_y[-1])

    @property
    def length(self) -> float:
        return float(self.wall_x[-1])

    def wall_fn(self):
        """Interpolated wall callable x -> (y, dy/dx) for direct analysis."""
        xs, ys = self.wall_x, self.wall_y
        dydx = np.gradient(ys, xs)

        def wall(x):
            return (float(np.interp(x, xs, ys)), float(np.interp(x, xs, dydx)))
        return wall


def design_planar_mln(Me: float, gamma: float = 1.4, n: int = 100,
                      theta_min_deg: float = 0.05) -> PlanarMLN:
    """Design a planar sharp-corner MLN for exit Mach ``Me``.

    Parameters
    ----------
    Me : target (design) exit Mach number
    gamma : ratio of specific heats
    n : number of characteristics in the corner fan
    theta_min_deg : flow angle of the first (weakest) fan characteristic
    """
    if Me <= 1.0:
        raise ValueError("Me must be supersonic")
    if n < 2:
        raise ValueError("need at least 2 characteristics")
    gas = Gas(gamma)
    nu_e = float(gas.prandtl_meyer(Me))
    theta_max = 0.5 * nu_e
    theta_min = math.radians(theta_min_deg)
    if theta_min >= theta_max:
        raise ValueError("theta_min exceeds theta_max; reduce theta_min_deg")

    thetas = np.linspace(theta_min, theta_max, n)     # corner fan angles
    corner = (0.0, 1.0)

    def node_from(theta, nu, x, y) -> _Node:
        M = float(gas.inv_prandtl_meyer(nu))
        return _Node(x, y, theta, nu, M, math.asin(1.0 / M))

    # state (not position) of each fan characteristic at the corner
    fan_state = [node_from(float(t), float(t), *corner) for t in thetas]
    # last known node on each fan C- (starts at the corner)
    fan_last = list(fan_state)
    fan_trails = [[(corner[0], corner[1])] for _ in range(n)]

    wall_nodes = [_Node(corner[0], corner[1], theta_max, nu_e, Me, 0.0)]
    # (the corner "wall node" only carries position and angle theta_max)
    wall_theta_prev = theta_max
    lines: list[list[_Node]] = []

    for el in range(n):                    # C+ line index (0-based)
        line: list[_Node] = []
        Km_l = 2.0 * float(thetas[el])     # K- of fan char el
        Kp_l = -Km_l                       # K+ carried by this C+ line

        # ---- axis point of fan char el
        p = fan_last[el]
        nu4 = Km_l
        ax = node_from(0.0, nu4, 0.0, 0.0)
        phi = 0.5 * (p.theta + ax.theta) - 0.5 * (p.mu + ax.mu)
        x4 = p.x - p.y * math.cos(phi) / math.sin(phi)
        ax.x, ax.y = x4, 0.0
        line.append(ax)
        fan_trails[el].append((ax.x, ax.y))
        prev = ax

        # ---- interior crossings with the remaining fan chars
        for i in range(el + 1, n):
            th_i = float(thetas[i])
            theta4 = th_i - float(thetas[el])
            nu4 = th_i + float(thetas[el])
            nd = node_from(theta4, nu4, 0.0, 0.0)
            q = fan_last[i]
            phi_m = 0.5 * (q.theta + nd.theta) - 0.5 * (q.mu + nd.mu)
            phi_p = 0.5 * (prev.theta + nd.theta) + 0.5 * (prev.mu + nd.mu)
            nd.x, nd.y = _intersect(q.x, q.y, phi_m, prev.x, prev.y, phi_p)
            fan_last[i] = nd
            fan_trails[i].append((nd.x, nd.y))
            line.append(nd)
            prev = nd

        # ---- wall point (wave cancellation): state equals last node's state
        wn = _Node(0.0, 0.0, prev.theta, prev.nu, prev.M, prev.mu)
        w_prev = wall_nodes[-1]
        phi_w = 0.5 * (wall_theta_prev + wn.theta)
        phi_c = prev.theta + prev.mu
        wn.x, wn.y = _intersect(w_prev.x, w_prev.y, phi_w, prev.x, prev.y, phi_c)
        wall_nodes.append(wn)
        wall_theta_prev = wn.theta
        line.append(wn)
        lines.append(line)

    res = PlanarMLN(gas=gas, Me=Me, n=n, theta_max=theta_max, lines=lines,
                    fan_trails=[np.array(t) for t in fan_trails])
    res.wall_x = np.array([w.x for w in wall_nodes])
    res.wall_y = np.array([w.y for w in wall_nodes])
    res.wall_theta = np.array([theta_max] + [w.theta for w in wall_nodes[1:]])
    return res
