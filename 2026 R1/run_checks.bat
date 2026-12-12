@echo off
rem Runs run_checks.py with the Python of the package environment (.venv, made by setup.bat).
rem Run by double-clicking, or from a terminal:  run_checks.bat
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo no environment found: run setup.bat first
    pause
    exit /b 1
)
.venv\Scripts\python run_checks.py
pause
