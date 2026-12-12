#!/bin/sh
# Runs run_checks.py with the Python of the package environment (.venv, made by setup.sh).
# Run from a terminal:  sh run_checks.sh   (from any folder; give the path to this file)
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "no environment found: run  sh setup.sh  first"
    exit 1
fi
exec .venv/bin/python run_checks.py
