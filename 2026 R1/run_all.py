"""
run_all.py -- run every script of the package in order, with progress and timing.

No arguments. Start it with the Python of the package environment, from any folder:
    macOS / Linux:  sh run_all.sh        (or: .venv/bin/python run_all.py)
    Windows:        run_all.bat          (or: .venv\\Scripts\\python run_all.py)
Each step starts a new interpreter on one script; its output appears as it runs and is also
written to python/output/run_all.log. The run stops at the first step that fails.
Total time about one and a half to two hours, most of it in the last two steps.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "python")
LOG = os.path.join(PY, "output", "run_all.log")

# (label, script relative to python/, expected time)
CHECKS = [
    ("tests", "-m pytest -q tests", "seconds"),
    ("Listing 1: signature and Chen's identity", "listings/listing1_signature_chen.py", "seconds"),
    ("Listing 2: shuffle product and elimination", "listings/listing2_elimination.py", "seconds"),
    ("Listing 3: two-segment inversion", "listings/listing3_two_piece.py", "seconds"),
    ("core words and the 48 rules", "shuffle.py", "seconds"),
    ("curve snapshots", "curves_load.py", "seconds"),
]
LONG = [
    ("Listing 4: one inversion of the DI1 curve", "listings/listing4_di1_call.py",
     "about 3 min, silent until the end"),
    ("two-segment inversions and four/five-segment regressions", "fig_inversion_examples.py", "about 10 min"),
    ("semicircle and digit 5", "fig_general_2d.py", "a few minutes"),
    ("DI1 and Treasury inversions, level sweep (Section 5)", "fig_curve_inversion.py",
     "about 15 min"),
    ("segment and level sweep", "sweep_config.py", "5-8 min"),
    ("weights comparison", "weights_comparison.py", "40-70 min"),
]


def run(steps, title):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    t_all = time.time()
    with open(LOG, "a") as log:
        def say(msg):
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()
        say(f"\n=== {title}: {len(steps)} steps, {time.strftime('%Y-%m-%d %H:%M:%S')}, "
            f"Python {sys.version.split()[0]} at {sys.executable}")
        for k, (label, target, expected) in enumerate(steps, 1):
            say(f"\n--- [{k}/{len(steps)}] {label}  ({expected})  "
                f"started {time.strftime('%H:%M:%S')}")
            args = target.split() if target.startswith("-m ") else [os.path.join(PY, target)]
            t0 = time.time()
            proc = subprocess.Popen([sys.executable, "-u"] + args, cwd=PY, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line); log.flush()
            proc.wait()
            dt = time.time() - t0
            if proc.returncode != 0:
                say(f"--- [{k}/{len(steps)}] FAILED after {dt:.1f} s (exit code {proc.returncode}); "
                    f"stopping. The output above shows the error; the log is {LOG}")
                sys.exit(proc.returncode)
            say(f"--- [{k}/{len(steps)}] done in {dt:.1f} s")
        say(f"\n=== {title}: all {len(steps)} steps done in {(time.time() - t_all) / 60:.1f} min; "
            f"outputs in {os.path.join(PY, 'output')}")


if __name__ == "__main__":
    run(CHECKS + LONG, "run_all")
