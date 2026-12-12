"""
run_checks.py -- the quick part of run_all.py: the tests, Listings 1-3, the 48 rules and the
curve snapshots. No arguments; under a minute. Start it with the Python of the package
environment, from any folder:
    macOS / Linux:  sh run_checks.sh     (or: .venv/bin/python run_checks.py)
    Windows:        run_checks.bat       (or: .venv\\Scripts\\python run_checks.py)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all import CHECKS, run

if __name__ == "__main__":
    run(CHECKS, "run_checks")
