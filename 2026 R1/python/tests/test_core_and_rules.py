"""Section 3 and Proposition 1: the elimination keeps exactly the Lyndon words; the rules Q_m hold."""
import itertools
import math

import numpy as np
import sympy as sp

from coresig import Words, piecewise_signature
from shuffle import core_and_rules, entry, is_lyndon, shuffle


def lyndon(d, m):
    return sorted(w for n in range(1, m + 1)
                  for w in itertools.product(range(1, d + 1), repeat=n) if is_lyndon(w))


def test_shuffle_product():
    sh = shuffle((1, 2), (3, 4))
    assert sum(sh.values()) == math.comb(4, 2)
    assert set(sh) == {(1, 2, 3, 4), (1, 3, 2, 4), (1, 3, 4, 2),
                       (3, 1, 2, 4), (3, 1, 4, 2), (3, 4, 1, 2)}
    assert shuffle((1,), (1,))[(1, 1)] == 2


def test_core_is_lyndon_binary():
    core, Q = core_and_rules(2, 5)
    assert sorted(core) == lyndon(2, 5)
    assert len(core) == 14 and len(Q) == 48          # Table 1; Section S1 of the supplement


def test_core_is_lyndon_ternary():
    core, Q = core_and_rules(3, 4)
    assert sorted(core) == lyndon(3, 4)
    assert len(core) == 32                           # Witt: 3 + 3 + 8 + 18


def test_rules_hold_on_a_path():
    # every rule Q_w, evaluated at the core entries of a three-segment path, gives its entry
    words = Words(5)
    sig = piecewise_signature([0.0, 0.3, 0.65, 1.2], [0.8, -1.7, 2.4], words)
    core, Q = core_and_rules(2, 5)
    values = {entry(w): sp.Float(sig[w], 30) for w in core}
    for w, q in Q.items():
        assert math.isclose(float(q.subs(values)), sig[w], rel_tol=1e-9, abs_tol=1e-12), w


def test_rules_have_rational_coefficients():
    _, Q = core_and_rules(2, 4)
    for q in Q.values():
        assert all(c.is_Rational for c in sp.Poly(q).coeffs())
