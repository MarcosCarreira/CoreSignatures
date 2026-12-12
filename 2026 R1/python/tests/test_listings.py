"""The printed listings are the code that runs, and each listing file runs on its own:
python/listings/ matches what make_listings.py builds from coresig.py, shuffle.py and
curves_load.py; the printed parts fit the page; every file imports only standard-library and
pip packages and runs from an empty folder."""
import ast
import os
import shutil
import subprocess
import sys

import make_listings as ml

ALLOWED = {"__future__", "itertools", "math", "dataclasses", "typing", "collections", "io",
           "numpy", "scipy", "sympy", "pandas"}


def test_listings_match_sources():
    for fn, (printed, full) in ml.build().items():
        with open(os.path.join(ml.OUT, fn)) as fh:
            assert fh.read() == full, fn
        assert ml.printed_part(full) == printed, fn


def test_printed_parts_fit_the_page():
    for fn, (printed, full) in ml.build().items():
        assert all(len(s) <= ml.WIDTH for s in printed.splitlines()), fn
        assert all(ord(c) < 128 for c in full), fn


def test_listings_import_no_local_module():
    for fn in ml.build():
        with open(os.path.join(ml.OUT, fn)) as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [(node.module or "").split(".")[0]]
            else:
                continue
            assert set(mods) <= ALLOWED, (fn, mods)


def run_alone(tmp_path, fn, replace=None):
    """Copy one listing into an empty folder and run it there, isolated from python/."""
    src = os.path.join(ml.OUT, fn)
    dst = tmp_path / fn
    text = open(src).read()
    if replace:
        text = text.replace(*replace)
    dst.write_text(text)
    out = subprocess.run([sys.executable, "-I", str(dst)], cwd=tmp_path, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_listing1_runs_alone(tmp_path):
    out = run_alone(tmp_path, "listing1_signature_chen.py")
    assert "sigma_12 = -0.76" in out


def test_listing2_runs_alone(tmp_path):
    out = run_alone(tmp_path, "listing2_elimination.py")
    assert out.startswith("14 core words, 48 rules")


def test_listing3_runs_alone(tmp_path):
    out = run_alone(tmp_path, "listing3_two_piece.py")
    assert "'t1': 0.4" in out and "'beta2': -2.0" in out


def test_listing4_runs_alone(tmp_path):
    # one start instead of 24, to keep the test short; the call is otherwise the printed one
    out = run_alone(tmp_path, "listing4_di1_call.py", ("n_starts=24", "n_starts=1"))
    assert out.startswith("[")
