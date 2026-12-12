#!/bin/sh
# Set up the package environment, once: creates .venv next to this file, installs the
# packages of python/requirements.txt into it, and runs the tests (about a minute).
# Run from a terminal:  sh setup.sh   (from any folder; give the path to this file)
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "creating the environment .venv"
    python3 -m venv .venv
fi
echo "installing the packages"
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r python/requirements.txt
echo "running the tests"
.venv/bin/python -m pytest -q python/tests
echo "setup done; next: sh run_checks.sh (under a minute) or sh run_all.sh (about two hours)"
