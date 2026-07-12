import math

import numpy as np
import pytest

from nozzlemoc.uq import sobol_indices


def ishigami(X, a=7.0, b=0.1):
    X = np.atleast_2d(X)
    return (np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2
            + b * X[:, 2] ** 4 * np.sin(X[:, 0]))


def test_sobol_ishigami():
    a, b = 7.0, 0.1
    V = a ** 2 / 8 + b * math.pi ** 4 / 5 + b ** 2 * math.pi ** 8 / 18 + 0.5
    S1 = 0.5 * (1 + b * math.pi ** 4 / 5) ** 2 / V
    S2 = (a ** 2 / 8) / V
    ST3 = (8 * b ** 2 * math.pi ** 8 / 225) / V + 0.0  # interaction only
    res = sobol_indices(ishigami, [(-math.pi, math.pi)] * 3, n_base=4096,
                        vectorized=True, seed=42)
    assert res.S1[0] == pytest.approx(S1, abs=0.03)
    assert res.S1[1] == pytest.approx(S2, abs=0.03)
    assert res.S1[2] == pytest.approx(0.0, abs=0.03)
    assert res.ST[1] == pytest.approx(S2, abs=0.03)     # x2: no interactions
    assert res.ST[2] == pytest.approx(ST3, abs=0.03)
    assert res.n_eval == 4096 * 5


def test_sobol_additive_model():
    """Purely additive model: S1 == ST and they sum to 1."""
    res = sobol_indices(lambda X: 2 * X[:, 0] + 5 * X[:, 1],
                        [(0, 1), (0, 1)], n_base=2048, vectorized=True)
    assert res.S1.sum() == pytest.approx(1.0, abs=0.02)
    assert np.allclose(res.S1, res.ST, atol=0.02)
    assert res.S1[1] > res.S1[0]
