"""
Listing 3: the two-segment inversion of Section 4.1; the demonstration recovers t1 = 0.4
and the slopes 1 and -2.

Written by make_listings.py. Self-contained: run it with `python <this file>` from any folder.
The lines between the print markers are the listing printed in the paper.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import brentq, differential_evolution, least_squares

# >>> print
# from coresig.py (imports: numpy as np, scipy.optimize.brentq)
def _two_piece_given_t1(t1: float, z: dict, T: float) -> tuple[float, float]:
    """Solve equations 2 and 3 (levels 1-2) for the slopes, given the breakpoint."""
    a = T - t1
    A = np.array([[t1, a], [0.5 * t1 ** 2, 0.5 * a ** 2 + t1 * a]])
    b1, b2 = np.linalg.solve(A, [z[(2,)], z[(1, 2)]])
    return float(b1), float(b2)

def two_piece_inversion(target: dict, drop: int = 5, n_scan: int = 400) -> list[dict]:
    """
    Two-segment inversion of a level-3 core signature {z1, z2, z12, z112, z122}.

    T = z1 fixes the duration; equations 2-3 fix the slopes for each breakpoint
    t1; the remaining level-3 equation (4 or 5, the other one being `drop`) is
    solved for t1 by a bracketing scan. Returns every root found, as dicts with
    keys t1, beta1, beta2, T, and the residual of the dropped equation.
    """
    words = Words(3)
    T = target[(1,)]
    keep = (1, 1, 2) if drop == 5 else (1, 2, 2)
    dropped = (1, 2, 2) if drop == 5 else (1, 1, 2)

    def resid(t1):
        b1, b2 = _two_piece_given_t1(t1, target, T)
        s = piecewise_signature([0.0, t1, T], [b1, b2], words)
        return s[keep] - target[keep]

    grid = np.linspace(1e-6 * T, T * (1 - 1e-6), n_scan)
    vals = np.array([resid(g) for g in grid])
    roots = []
    for i in range(len(grid) - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            t1 = brentq(resid, grid[i], grid[i + 1], xtol=1e-14)
            b1, b2 = _two_piece_given_t1(t1, target, T)
            s = piecewise_signature([0.0, t1, T], [b1, b2], words)
            roots.append(dict(t1=t1, beta1=b1, beta2=b2, T=T,
                              residual_dropped=s[dropped] - target[dropped]))
    return roots
# <<< print


# supporting code from coresig.py (not printed)
def is_lyndon(w: tuple) -> bool:
    """w is Lyndon iff it is strictly smaller than every non-trivial rotation."""
    return all(w < w[k:] + w[:k] for k in range(1, len(w)))

def lyndon_words(m: int) -> list[tuple]:
    """Lyndon words on {1, 2} of length 1..m, level then lex order (the core index C_m)."""
    out = []
    for n in range(1, m + 1):
        out.extend(w for w in itertools.product((1, 2), repeat=n) if is_lyndon(w))
    return out

@dataclass
class Words:
    """All words of length 0..m, their Chen splits, and the core (Lyndon) index."""
    m: int
    all: list[tuple] = field(init=False)
    splits: dict = field(init=False)
    core: list[tuple] = field(init=False)

    def __post_init__(self):
        self.all = [()] + [w for n in range(1, self.m + 1)
                           for w in itertools.product((1, 2), repeat=n)]
        self.splits = {w: [(w[:j], w[j:]) for j in range(len(w) + 1)] for w in self.all}
        self.core = lyndon_words(self.m)

    def by_level(self, l: int) -> list[tuple]:
        return [w for w in self.core if len(w) == l]

def segment_signature(slope: float, dt: float, words: Words) -> dict:
    """sigma_w of the segment (1, slope) of duration dt: prod(slopes) dt^|w| / |w|!."""
    sig = {(): 1.0}
    for w in words.all[1:]:
        n2 = sum(1 for c in w if c == 2)
        sig[w] = slope ** n2 * dt ** len(w) / math.factorial(len(w))
    return sig

def chen(s1: dict, s2: dict, words: Words) -> dict:
    """Chen's identity, componentwise: z_w = sum_j x_{w[:j]} y_{w[j:]}."""
    return {w: sum(s1[u] * s2[v] for u, v in words.splits[w]) for w in words.all}

def piecewise_signature(breakpoints: Sequence[float], slopes: Sequence[float],
                        words: Words) -> dict:
    """Signature of the path with slope slopes[i] on (breakpoints[i], breakpoints[i+1])."""
    dts = np.diff(np.asarray(breakpoints, float))
    if len(dts) != len(slopes):
        raise ValueError("need one slope per interval")
    sig = segment_signature(float(slopes[0]), float(dts[0]), words)
    for b, dt in zip(slopes[1:], dts[1:]):
        sig = chen(sig, segment_signature(float(b), float(dt), words), words)
    return sig


if __name__ == "__main__":
    target = piecewise_signature([0.0, 0.4, 1.0], [1.0, -2.0], Words(3))
    for r in two_piece_inversion(target):
        print({k: round(v, 10) for k, v in r.items()})
