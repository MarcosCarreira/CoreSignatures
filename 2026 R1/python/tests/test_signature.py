"""Section 2: segment signature (3), Chen's identity (5), signature of samples and of smooth paths."""
import math

import numpy as np

from coresig import (Words, chen, piecewise_signature, segment_signature, signature_of_samples,
                     signature_of_smooth)

W4 = Words(4)


def test_segment_closed_form():
    s = segment_signature(-1.5, 0.7, W4)
    assert s[(1, 2, 2)] == (-1.5) ** 2 * 0.7 ** 3 / 6
    assert s[(2, 1, 2, 1)] == (-1.5) ** 2 * 0.7 ** 4 / 24


def test_chen_is_associative():
    a, b, c = (segment_signature(x, t, W4) for x, t in [(1.0, 0.3), (-2.0, 0.5), (0.5, 0.2)])
    left, right = chen(chen(a, b, W4), c, W4), chen(a, chen(b, c, W4), W4)
    assert all(math.isclose(left[w], right[w], rel_tol=1e-12, abs_tol=1e-15) for w in W4.all)


def test_samples_equal_piecewise():
    t = np.array([0.0, 0.2, 0.55, 1.0])
    y = np.array([0.0, 0.3, -0.1, 0.4])
    a = signature_of_samples(t, y, W4)
    b = piecewise_signature(t, np.diff(y) / np.diff(t), W4)
    assert all(math.isclose(a[w], b[w], rel_tol=1e-12, abs_tol=1e-15) for w in W4.all)


def test_shuffle_identity_level_two():
    # s_1 s_2 = s_12 + s_21 for any path
    s = piecewise_signature([0.0, 0.4, 1.0], [1.0, -2.0], W4)
    assert math.isclose(s[(1,)] * s[(2,)], s[(1, 2)] + s[(2, 1)], rel_tol=1e-12)


def test_smooth_signature_of_a_segment():
    # f(t) = 3t on [0, 1] is one segment: the trapezoid integration matches (3) up to its
    # O(h^2) grid error (h = 1/2000)
    s = signature_of_smooth(lambda t: 3 * t, lambda t: 3 + 0 * t, W4, N=2000)
    exact = segment_signature(3.0, 1.0, W4)
    assert all(math.isclose(s[w], exact[w], rel_tol=1e-6, abs_tol=1e-12) for w in W4.all)
