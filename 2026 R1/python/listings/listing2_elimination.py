"""
Listing 2: the shuffle product (4) and the lexicographic elimination of Section 3.1.

Written by make_listings.py. Self-contained: run it with `python <this file>` from any folder.
The lines between the print markers are the listing printed in the paper.
"""
import itertools
from collections import Counter

import sympy as sp

# >>> print
# from shuffle.py (imports: itertools, collections.Counter, sympy as sp)
def shuffle(u: tuple, v: tuple) -> Counter:
    """The shuffles of the words u and v, with multiplicities (equation 4)."""
    if not u or not v:
        return Counter([u + v])
    out = Counter()
    for w, c in shuffle(u[1:], v).items():
        out[u[:1] + w] += c
    for w, c in shuffle(u, v[1:]).items():
        out[v[:1] + w] += c
    return out

def entry(w: tuple) -> sp.Symbol:
    """The symbol s_w of the signature entry indexed by the word w."""
    return sp.Symbol("s" + "".join(map(str, w)))

def core_and_rules(d: int, m: int) -> tuple[list, dict]:
    """
    Level by level, the words are processed in increasing lexicographic order and an
    entry is kept when the shuffle relations do not express it through the entries
    kept earlier at that level and the entries of lower levels.
    Returns (core, Q): the kept words, and Q[w] = polynomial in core entries for every
    other word w with |w| <= m.
    """
    core, Q = [], {}
    for n in range(1, m + 1):
        words = list(itertools.product(range(1, d + 1), repeat=n))
        cols = sorted(words, reverse=True)  # decreasing lexicographic order
        # one relation (4) for each product s_u s_v with |u| + |v| = n
        rows, products = [], []
        for k in range(1, n // 2 + 1):
            for u in itertools.product(range(1, d + 1), repeat=k):
                for v in itertools.product(range(1, d + 1), repeat=n - k):
                    sh = shuffle(u, v)
                    rows.append([sh[w] for w in cols])
                    products.append(sp.expand(Q.get(u, entry(u)) * Q.get(v, entry(v))))
        if not rows:  # level 1: no relations, both letters kept
            core += sorted(words)
            continue
        # row reduction, recording the combination of products behind each row
        N = len(cols)
        R, pivots = sp.Matrix(rows).row_join(sp.eye(len(rows))).rref()
        pivots = [p for p in pivots if p < N]
        free = [w for j, w in enumerate(cols) if j not in pivots]
        core += sorted(free)
        # row i: s_p + sum over free f of R[i, f] s_f = sum_k R[i, N + k] products[k]
        for i, p in enumerate(pivots):
            rhs = sum(R[i, N + k] * products[k] for k in range(len(rows)))
            lhs_free = sum(R[i, cols.index(f)] * entry(f) for f in free)
            Q[cols[p]] = sp.expand(rhs - lhs_free)
    return core, Q
# <<< print


if __name__ == "__main__":
    core, Q = core_and_rules(2, 5)
    print(len(core), "core words,", len(Q), "rules through level 5 (14 and 48)")
    print("s21 =", Q[(2, 1)])
    print("s221 =", Q[(2, 2, 1)])
