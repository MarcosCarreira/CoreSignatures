@echo off
rem Set up the package environment, once: creates .venv next to this file, installs the
rem packages of python\requirements.txt into it, and runs the tests (about a minute).
rem Run by double-clicking, or from a terminal:  setup.bat
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo creating the environment .venv
    py -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 goto :fail
)
echo installing the packages
.venv\Scripts\python -m pip install --upgrade pip
if errorlevel 1 goto :fail
.venv\Scripts\python -m pip install -r python\requirements.txt
if errorlevel 1 goto :fail
echo running the tests
.venv\Scripts\python -m pytest -q python\tests
if errorlevel 1 goto :fail
echo setup done; next: run_checks.bat (under a minute) or run_all.bat (about two hours)
pause
exit /b 0
:fail
echo setup stopped at the step above
pause
exit /b 1
