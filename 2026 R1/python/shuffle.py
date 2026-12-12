"""
shuffle.py -- the shuffle product and the lexicographic elimination of Section 3.1.

core_and_rules(d, m) returns the core words of the alphabet {1, ..., d} up to level m
and the substitution rules Q_m, which express every other signature entry as a
polynomial in the core entries. By Proposition 1 the core words are the Lyndon words.
Any alphabet size d and level m; exact rational arithmetic (SymPy).

Run without arguments: checks the core sizes of Table 1 against the Lyndon words for
d = 2 (m <= 6), d = 3 (m <= 5) and d = 4 (m <= 4), prints the number of rules for
d = 2 through level 5 (48, Section S1 of the supplement) and writes those rules to
output/rules_d2_m5.txt next to this file. Seconds.
"""
import itertools
import os
import time
from collections import Counter

import sympy as sp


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


def is_lyndon(w: tuple) -> bool:
    """w is Lyndon iff it is strictly smaller than every non-trivial rotation."""
    return all(w < w[k:] + w[:k] for k in range(1, len(w)))


def rule_text(w: tuple, q) -> str:
    return f"{entry(w)} = {q}"


if __name__ == "__main__":
    t0 = time.time()
    for d, m in [(2, 6), (3, 5), (4, 4)]:
        core, Q = core_and_rules(d, m)
        sizes = [sum(1 for w in core if len(w) <= n) for n in range(1, m + 1)]
        lyndon = sorted(w for n in range(1, m + 1)
                        for w in itertools.product(range(1, d + 1), repeat=n)
                        if is_lyndon(w))
        same = sorted(core) == lyndon
        print(f"d={d} m={m}: core sizes {sizes}, core = Lyndon words: {same},"
              f" {len(Q)} rules  [{time.time() - t0:.1f} s]", flush=True)
    core, Q = core_and_rules(2, 5)
    print(f"d=2, levels 1-5: {len(Q)} rules", flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "output", "rules_d2_m5.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        for w in sorted(Q, key=lambda w: (len(w), w)):
            fh.write(rule_text(w, Q[w]) + "\n")
    print(f"wrote {os.path.normpath(out)}  [{time.time() - t0:.1f} s]")
