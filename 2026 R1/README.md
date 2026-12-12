# Core Signatures and Inversions — Wilmott revision 1 (December 2026)

Companion package for the revised manuscript *Core Signatures and Inversions*
(Wilmott, MS WP-1259, revision 1), by Marcos Costa Santos Carreira.

## Contents

| Path | What it is |
|---|---|
| `CoreSignaturesAndInversions_Wilmott_R1cut_2026-12-12.pdf` | the manuscript (23 pages, Listings 1–4 included) and its source `CoreSignaturesAndInversions_Wilmott_R1cut_2026-09.tex` |
| `CoreSignaturesAndInversions_Wilmott_R1_Supplement_2026-12-12.pdf` | the supplement (7 pages) and its source: S1 the 48 substitution rules through level 5, S2 the closed-form two-segment solutions and the three-segment matching system, S3 the figures of the worked examples other than the DI1 curve; every proof is in the manuscript |
| `breakcites.sty` | a two-line local stand-in for the `breakcites` package, used only if your TeX installation lacks it |
| `setup.sh`, `setup.bat` | create the environment `.venv`, install the packages, run the tests (see Running) |
| `run_checks.py`, `run_checks.sh`, `run_checks.bat` | the quick checks, under a minute |
| `run_all.py`, `run_all.sh`, `run_all.bat` | every script in order, about two hours, with a log in `python/output/run_all.log` |
| `python/coresig.py` | the module: binary word index and Lyndon words (`Words`), segment signature, Chen product and piecewise-linear signature, signature of samples and of smooth paths, two-segment inversion (`two_piece_inversion`), target-magnitude weights (`variance_equalising_weights`, legacy name), multistart weighted regression for time-ordered paths (`weighted_regression`) and for planar paths (`weighted_regression_2d`), curve path construction (`curve_path`) |
| `python/shuffle.py` | the shuffle product and the lexicographic elimination of Section 3.1 (`core_and_rules(d, m)`), for any alphabet size and level, in exact rational arithmetic (SymPy) |
| `python/listings/` | the four listings printed in the manuscript, each a complete program that needs only pip packages and runs from any folder: Listing 1 signature and Chen's identity, Listing 2 shuffle product and elimination, Listing 3 two-segment inversion, Listing 4 one inversion of the DI1 curve (with the code and the curve snapshot it needs copied in). The printed part of each file lies between the lines `# >>> print` and `# <<< print` |
| `python/make_listings.py` | writes `listings/` from `coresig.py`, `shuffle.py` and `curves_load.py`, so that the printed code is the code that runs |
| `python/tests/` | the test suite (pytest, a few seconds): see below |
| `python/curves_load.py` | loaders for the two curves; the snapshots of the paper are embedded in the module, so no data folder is needed |
| `python/data/di1_source_snapshot.csv`, `h15_source_snapshot.csv` | the DI1 curve of 7 November 2023 (B3) and the US Treasury constant-maturity curve of 11 October 2023 (Federal Reserve H.15) used in Section 5, as a record; the code reads the embedded copies, and a test checks that they are identical |
| `python/data/digit5_points.csv` | the eight knots (seven segments) of the digit-5 path, as a record; `fig_general_2d.py` holds them as a constant |
| `python/fig_inversion_examples.py` | the two-segment inversions and the four- and five-segment regressions (Figure 1, Section S3) — about ten minutes |
| `python/fig_general_2d.py` | the semicircle and the digit 5 (Section S3) — a few minutes |
| `python/fig_curve_inversion.py` | the DI1 and Treasury inversions and the results table of Section 5 (it also writes the level-sweep and axis-weights figures, not printed) — about fifteen minutes at 24 starts |
| `python/sweep_config.py`, `python/weights_comparison.py` | the segment/level sweep and the weights comparison of Section 5; `_figs/*.csv` hold their saved outputs |
| `_figs/` | the figures and tables of the recorded runs, as printed in the paper; reruns write to `python/output/` and leave `_figs/` unchanged |

## Running

Nothing below depends on the folder you start in, on environment variables such as
`PYTHONPATH`, or on an earlier Python session: each command starts a new interpreter, and each
script finds the modules next to it and writes its outputs to `python/output/`, which it creates.
The curve data are embedded in the code, so no data file is read.

You need Python 3.9 or newer (tested with Python 3.13, NumPy 2.5, SciPy 1.18, SymPy 1.14,
pandas 3.1, Matplotlib 3.11 and pytest 9.2). To check, type `python3 --version` (macOS, Linux)
or `py --version` (Windows) in a terminal; if Python is missing, install it from
<https://www.python.org/downloads/>.

### With the batch files

Three files in this folder do everything. Each creates or uses a Python environment `.venv` in
this folder, so the packages installed for this package stay apart from any other Python
installation.

| Step | macOS / Linux (in a terminal) | Windows (double-click, or in a terminal) | Time |
|---|---|---|---|
| 1. Set up, once: create `.venv`, install the packages, run the tests | `sh setup.sh` | `setup.bat` | about a minute; ends with `24 passed` |
| 2. Quick checks: the tests, Listings 1-3, the 48 rules, the curves | `sh run_checks.sh` | `run_checks.bat` | under a minute |
| 3. Everything: the checks, Listing 4 and every figure and table script | `sh run_all.sh` | `run_all.bat` | about two hours |

On macOS, open Terminal, type `sh ` (with the space), drag the file from the Finder into the
window, and press Return; this works from any folder. `run_checks` and `run_all` print a
header for each step with its expected time, the script's own output as it runs, and the time
each step took; they stop at the first step that fails, and they also write everything to
`python/output/run_all.log`. The steps of `run_all`, in order, are those of the table in
step 3 below.

### By hand

#### 1. Set up, once

Open a new terminal in the folder that holds this README (`2026 R1`).

macOS or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r python/requirements.txt
```

Windows (PowerShell):

```
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r python\requirements.txt
```

In a later terminal, activate the environment again (the `source` or `Activate.ps1` line)
before running anything.

#### 2. Check the installation

```
python -m pytest -q python/tests
```

It takes a few seconds and should end with `24 passed`.

#### 3. Run

Run each line on its own; on Windows write the paths with `\`. The times are approximate
(test runs on a two-core machine and the scripts' own estimates); the first figure script in a new environment can pause for
10-30 seconds before its first line while Matplotlib builds its font cache.

| Command | Time | What it prints and writes |
|---|---|---|
| `python python/listings/listing1_signature_chen.py` | seconds | the core words to level 4, one signature entry, the level-2 shuffle check (about 1e-16) |
| `python python/listings/listing2_elimination.py` | seconds | 14 core words and 48 rules through level 5, two of the rules |
| `python python/listings/listing3_two_piece.py` | seconds | the two-segment inversion recovering t1 = 0.4 and the slopes 1 and -2 |
| `python python/listings/listing4_di1_call.py` | about 3 min | the four DI1 elbows (u = 0.045, 0.199, 0.323, 0.719), the cost and the number of starts converged; silent until the end |
| `python python/shuffle.py` | seconds | core sizes against the Lyndon counts; writes `output/rules_d2_m5.txt` (the 48 rules of Section S1) |
| `python python/curves_load.py` | seconds | a summary of the two curves |
| `python python/fig_inversion_examples.py` | about 10 min | the two-segment inversions and the four- and five-segment regressions; writes `output/fig4_two_piece.*`, `fig4_multi_piece.*`, `inversion_examples.tex` |
| `python python/fig_general_2d.py` | a few minutes | the semicircle and the digit 5; writes `output/fig4_general_2d.*`, `general_2d.tex` |
| `python python/fig_curve_inversion.py` | about 15 min | the DI1 and Treasury inversions and the level sweep; writes `output/fig5_*.*`, `results_curve_inversion.tex` |
| `python python/sweep_config.py` | 5-8 min | one line per configuration (18); writes `output/sweep_config.csv`, `.tex` |
| `python python/weights_comparison.py` | 40-70 min | one line per start; writes `output/weights_comparison.csv`, `.tex` |

The settings of each script are constants at the top of the file; the scripts take no
arguments. Each file in `python/listings/` also runs on its own after being copied anywhere,
with only the packages above installed. The figures and tables printed in the paper are the
recorded runs in `_figs/`; a rerun writes to `python/output/` and leaves `_figs/` unchanged.

### Rebuilding the PDFs (optional)

From this folder: `pdflatex` on the manuscript three times, on the supplement twice (it reads
the manuscript's `.aux` for cross-references), then once more on the manuscript.
`breakcites.sty` is a local stand-in, used only if your TeX installation lacks that package.

## Tests

| File | What it checks |
|---|---|
| `test_signature.py` | the segment formula (3), associativity of Chen's identity (5), samples against piecewise slopes, the level-2 shuffle identity, the grid signature of a smooth path against (3) |
| `test_core_and_rules.py` | the shuffle product (4); the elimination keeps exactly the Lyndon words (Proposition 1) for d = 2, m = 5 (14 core words, 48 rules) and d = 3, m = 4 (32); every rule, evaluated at the core entries of a three-segment path, gives its entry; rational coefficients |
| `test_inversion.py` | the moment identity (Proposition 5) on a piecewise-linear path; recovery of a quartic from four moments (Corollary 6); the two-segment round trip; the regression recovers a three-segment path from its own level-5 core signature |
| `test_listings.py` | `listings/` matches what `make_listings.py` builds from the modules; the printed parts fit the page and are ASCII; the listings import no local module; each listing, copied into an empty folder, runs on its own (Listing 4 with one start instead of 24) |
| `test_curves.py` | the embedded curve snapshots equal the files in `python/data/`; the two curve dates load with 37 and 11 points |

## Notes

- `variance_equalising_weights` keeps its name for compatibility with earlier runs; it
  implements the target-magnitude schedule of Section 4.5.
- `weighted_regression_2d` matches the planar signature of the ordered vertices; segment
  durations do not enter its objective and it returns no traversal times (Section 4.3).
- Results in the paper are those of the runs recorded in `_figs/*.tex`; multistart searches are
  seeded (`SEED` in each script), and a start meeting the solver's stopping criteria is not
  thereby certified as a local minimum.
