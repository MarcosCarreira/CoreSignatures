"""
make_listings.py -- write the four listings printed in the paper into python/listings/,
taking the code from coresig.py, shuffle.py and curves_load.py, so that the printed code is
the code that runs. No arguments; seconds. Rerun after editing those modules, then recompile
the paper.

Each listing file is a complete program that needs only NumPy, SciPy, SymPy or pandas: it can
be copied anywhere and run with `python <file>`. The part printed in the paper lies between
the marker lines '# >>> print' and '# <<< print' (read by \\lstinputlisting with linerange);
the rest of the file holds the imports, the supporting functions copied from the modules, and
a short demonstration.

  listing1_signature_chen.py   Section 2   segment signature (3), Chen's identity (5)
  listing2_elimination.py      Section 3   shuffle product (4), lexicographic elimination
  listing3_two_piece.py        Section 4   two-segment inversion
  listing4_di1_call.py         Section 5   one inversion of the DI1 curve (about three minutes)
"""
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "listings")
WIDTH = 92                      # characters that fit across the printed page
BEGIN, END = "# >>> print", "# <<< print"


def extract(module, names):
    """The source of the named top-level functions, classes and constants, in the order given."""
    src = open(os.path.join(HERE, module)).read()
    lines = src.splitlines()
    found = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in names:
            start = node.lineno - 1
            if getattr(node, "decorator_list", None):
                start = node.decorator_list[0].lineno - 1
            found[name] = "\n".join(lines[start:node.end_lineno])
    missing = [n for n in names if n not in found]
    assert not missing, (module, missing)
    return "\n\n".join(found[n] for n in names) + "\n"


def docstring(title):
    return (f'"""\n{title}\n\nWritten by make_listings.py. Self-contained: run it with '
            f'`python <this file>` from any folder.\nThe lines between the print markers '
            f'are the listing printed in the paper.\n"""\n')


IMPORTS_CORESIG = ("from __future__ import annotations\n\n"
                   "import itertools\nimport math\nfrom dataclasses import dataclass, field\n"
                   "from typing import Callable, Sequence\n\n"
                   "import numpy as np\n"
                   "from scipy.optimize import brentq, differential_evolution, least_squares\n")
IMPORTS_SHUFFLE = ("import itertools\nfrom collections import Counter\n\nimport sympy as sp\n")

CHEN_SUPPORT = ["is_lyndon", "lyndon_words", "Words", "segment_signature", "chen",
                "piecewise_signature"]

LISTING4 = '''\
# one inversion of the DI1 curve of 7 November 2023 (fig_curve_inversion.py, abridged)
# from coresig.py: Words, curve_path, signature_of_samples, variance_equalising_weights,
# weighted_regression; from curves_load.py: load_di1, curve_on (copied into this file)
import numpy as np

# maturities in years, rates in percent
tau, rate = curve_on(load_di1(), "2023-11-07")
# u in [0, 1] on the square-root axis; x = rate - x0
u, x, x0 = curve_path(tau, rate, axis="sqrt")
words = Words(5)  # level 5: 14 core entries
target = signature_of_samples(u, x, words)  # signature of the linear interpolant
W = variance_equalising_weights(target, words)  # magnitude weights of Section 4.5
res = weighted_regression(target, n=5, words=words, weights=W,
                          n_starts=24, dt_min=0.02)
print(np.round(res["breakpoints"][1:-1], 3), res["cost"], res["n_starts_converged"])
'''


def build():
    """{file name: (printed text, full file text)}."""
    files = {}

    printed = ("# from coresig.py (imports: itertools, math, numpy as np, dataclasses)\n"
               + extract("coresig.py", CHEN_SUPPORT))
    demo = ('if __name__ == "__main__":\n'
            '    words = Words(4)\n'
            '    sig = piecewise_signature([0.0, 0.4, 1.0], [1.0, -2.0], words)\n'
            '    print("core words up to level 4:", words.core)\n'
            '    print("sigma_12 =", sig[(1, 2)])\n'
            '    print("shuffle check sigma_1 sigma_2 - sigma_12 - sigma_21 =",\n'
            '          sig[(1,)] * sig[(2,)] - sig[(1, 2)] - sig[(2, 1)])\n')
    files["listing1_signature_chen.py"] = (printed, (
        docstring("Listing 1: segment signature (3), Chen's identity (5) and the signature of a "
                  "piecewise-linear path.")
        + IMPORTS_CORESIG + "\n" + BEGIN + "\n" + printed + END + "\n\n\n" + demo))

    printed = ("# from shuffle.py (imports: itertools, collections.Counter, sympy as sp)\n"
               + extract("shuffle.py", ["shuffle", "entry", "core_and_rules"]))
    demo = ('if __name__ == "__main__":\n'
            '    core, Q = core_and_rules(2, 5)\n'
            '    print(len(core), "core words,", len(Q), "rules through level 5 (14 and 48)")\n'
            '    print("s21 =", Q[(2, 1)])\n'
            '    print("s221 =", Q[(2, 2, 1)])\n')
    files["listing2_elimination.py"] = (printed, (
        docstring("Listing 2: the shuffle product (4) and the lexicographic elimination of "
                  "Section 3.1.")
        + IMPORTS_SHUFFLE + "\n" + BEGIN + "\n" + printed + END + "\n\n\n" + demo))

    printed = ("# from coresig.py (imports: numpy as np, scipy.optimize.brentq)\n"
               + extract("coresig.py", ["_two_piece_given_t1", "two_piece_inversion"]))
    support = ("# supporting code from coresig.py (not printed)\n"
               + extract("coresig.py", CHEN_SUPPORT))
    demo = ('if __name__ == "__main__":\n'
            '    target = piecewise_signature([0.0, 0.4, 1.0], [1.0, -2.0], Words(3))\n'
            '    for r in two_piece_inversion(target):\n'
            '        print({k: round(v, 10) for k, v in r.items()})\n')
    files["listing3_two_piece.py"] = (printed, (
        docstring("Listing 3: the two-segment inversion of Section 4.1; the demonstration "
                  "recovers t1 = 0.4\nand the slopes 1 and -2.")
        + IMPORTS_CORESIG + "\n" + BEGIN + "\n" + printed + END + "\n\n\n" + support
        + "\n\n" + demo))

    support = ("# supporting code from coresig.py\n"
               + extract("coresig.py", ["DEFAULT_STARTS", "DEFAULT_SEED", "DT_MIN_FRACTION"]
                         + CHEN_SUPPORT
                         + ["signature_of_samples", "core_vector", "variance_equalising_weights",
                            "theta_to_path", "breakpoint_values", "weighted_regression",
                            "sqrt_time", "curve_path"])
               + "\n\n# supporting code from curves_load.py (the snapshot of 7 November 2023)\n"
               + extract("curves_load.py", ["DI1_SNAPSHOT", "DI1_MIN_TAU", "DI1_MAX_TAU",
                                            "load_di1", "curve_on"]))
    files["listing4_di1_call.py"] = (LISTING4, (
        docstring("Listing 4: one inversion of the DI1 curve of 7 November 2023, level 5, five "
                  "segments,\n24 starts (about three minutes).")
        + IMPORTS_CORESIG + "import io\n\nimport pandas as pd\n\n\n" + support + "\n\n"
        + BEGIN + "\n" + LISTING4 + END + "\n"))
    return files


def printed_part(text):
    """The lines between the print markers."""
    lines = text.splitlines()
    i, j = lines.index(BEGIN), lines.index(END)
    return "\n".join(lines[i + 1:j]) + "\n"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn, (printed, full) in build().items():
        lines = printed.splitlines()
        wide = [i + 1 for i, s in enumerate(lines) if len(s) > WIDTH]
        assert not wide, f"{fn}: printed lines wider than {WIDTH} characters: {wide}"
        assert all(ord(c) < 128 for c in full), f"{fn}: non-ASCII character"
        assert printed_part(full) == printed, fn
        with open(os.path.join(OUT, fn), "w") as fh:
            fh.write(full)
        print(f"{fn}: {len(lines)} printed lines, {len(full.splitlines())} in the file")
