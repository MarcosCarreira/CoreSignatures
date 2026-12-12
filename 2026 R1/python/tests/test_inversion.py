"""Section 4: moment identity (Proposition 5), polynomial recovery (Corollary 6), two segments,
and the weighted regression on an exactly representable target."""
import math

import numpy as np

from coresig import (Words, piecewise_signature, signature_of_smooth, two_piece_inversion,
                     weighted_regression)


def test_moment_identity_piecewise():
    # sigma_(1^{k-1},2) = int_0^T t^{k-1}/(k-1)! df for a piecewise-linear f
    bp, sl = np.array([0.0, 0.25, 0.7, 1.0]), np.array([1.3, -0.4, 2.0])
    words = Words(6)
    s = piecewise_signature(bp, sl, words)
    for k in range(1, 7):
        moment = sum(b * (bp[i + 1] ** k - bp[i] ** k) / math.factorial(k) for i, b in enumerate(sl))
        assert math.isclose(s[(1,) * (k - 1) + (2,)], moment, rel_tol=1e-12)


def test_polynomial_recovery():
    # Corollary 6: f(t) = sum_i alpha_i t^i on [0, 1] from sigma_(1^{l-1},2), l = 1..D, one solve
    alpha = np.array([0.5, -1.2, 0.7, 0.3])
    D = len(alpha)
    f = lambda t: sum(a * t ** (i + 1) for i, a in enumerate(alpha))
    fp = lambda t: sum(a * (i + 1) * t ** i for i, a in enumerate(alpha))
    s = signature_of_smooth(f, fp, Words(D), N=20_000)
    z = np.array([s[(1,) * (l - 1) + (2,)] for l in range(1, D + 1)])
    M = np.array([[i / ((l + i - 1) * math.factorial(l - 1)) for i in range(1, D + 1)]
                  for l in range(1, D + 1)])
    assert np.allclose(np.linalg.solve(M, z), alpha, atol=1e-5)


def test_two_segment_round_trip():
    target = piecewise_signature([0.0, 0.4, 1.0], [1.0, -2.0], Words(3))
    roots = two_piece_inversion(target)
    best = min(roots, key=lambda r: abs(r["residual_dropped"]))
    assert math.isclose(best["t1"], 0.4, abs_tol=1e-9)
    assert math.isclose(best["beta1"], 1.0, abs_tol=1e-8)
    assert math.isclose(best["beta2"], -2.0, abs_tol=1e-8)
    assert abs(best["residual_dropped"]) < 1e-12


def test_regression_recovers_three_segments():
    words = Words(5)
    target = piecewise_signature([0.0, 0.35, 0.7, 1.0], [1.0, -1.5, 0.8], words)
    res = weighted_regression(target, n=3, words=words, n_starts=8, seed=1)
    assert res["cost"] < 1e-20
    assert np.allclose(res["breakpoints"], [0.0, 0.35, 0.7, 1.0], atol=1e-6)
    assert np.allclose(res["slopes"], [1.0, -1.5, 0.8], atol=1e-5)
