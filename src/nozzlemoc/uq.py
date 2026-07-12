"""Sobol variance-based global sensitivity analysis (self-contained).

Saltelli's radial sampling scheme with scrambled Sobol' sequences
(scipy.stats.qmc) and the estimators recommended in Saltelli et al. (2010),
Computer Physics Communications 181:259:

    first-order  S_i  = mean( f(B) * (f(AB_i) - f(A)) ) / V
    total        ST_i = 0.5 * mean( (f(A) - f(AB_i))^2 ) / V     (Jansen 1999)

Cost: N * (d + 2) model evaluations for d inputs and N base samples.
Validated against the Ishigami function (tests/test_uq.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

__all__ = ["sobol_indices", "SobolResult"]


@dataclass
class SobolResult:
    names: list
    S1: np.ndarray             # first-order indices
    ST: np.ndarray             # total indices
    S1_ci: np.ndarray          # bootstrap 95% half-widths
    ST_ci: np.ndarray
    var: float
    mean: float
    n_eval: int


def sobol_indices(model, bounds, n_base: int = 1024, names=None,
                  seed: int = 0, n_boot: int = 200,
                  vectorized: bool = False) -> SobolResult:
    """Compute first-order and total Sobol indices of ``model``.

    Parameters
    ----------
    model : callable X -> y. If ``vectorized``, receives an (n, d) array and
        returns length-n array; otherwise called per-sample on 1-D arrays.
    bounds : sequence of (lo, hi) per input.
    n_base : base sample count N (power of 2 recommended); total model
        evaluations are N (d+2).
    """
    bounds = np.asarray(bounds, dtype=float)
    d = len(bounds)
    names = list(names) if names is not None else [f"x{i}" for i in range(d)]
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    base = sampler.random(n_base)
    A = qmc.scale(base[:, :d], bounds[:, 0], bounds[:, 1])
    B = qmc.scale(base[:, d:], bounds[:, 0], bounds[:, 1])

    def evaluate(X):
        if vectorized:
            return np.asarray(model(X), dtype=float)
        return np.array([float(model(x)) for x in X])

    fA = evaluate(A)
    fB = evaluate(B)
    fAB = np.empty((n_base, d))
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB[:, i] = evaluate(ABi)

    all_f = np.concatenate([fA, fB, fAB.ravel()])
    V = float(np.var(all_f))
    if V <= 0.0:
        raise ValueError("model output has zero variance over the bounds")

    def estimators(idx):
        fa, fb, fab = fA[idx], fB[idx], fAB[idx, :]
        v = np.var(np.concatenate([fa, fb]))
        s1 = np.mean(fb[:, None] * (fab - fa[:, None]), axis=0) / v
        st = 0.5 * np.mean((fa[:, None] - fab) ** 2, axis=0) / v
        return s1, st

    idx_all = np.arange(n_base)
    S1, ST = estimators(idx_all)
    rng = np.random.default_rng(seed)
    boots1 = np.empty((n_boot, d))
    bootst = np.empty((n_boot, d))
    for b in range(n_boot):
        idx = rng.integers(0, n_base, n_base)
        boots1[b], bootst[b] = estimators(idx)
    return SobolResult(names=names, S1=S1, ST=ST,
                       S1_ci=1.96 * boots1.std(axis=0),
                       ST_ci=1.96 * bootst.std(axis=0),
                       var=V, mean=float(np.mean(all_f)),
                       n_eval=n_base * (d + 2))
