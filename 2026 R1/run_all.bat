@echo off
rem Runs run_all.py with the Python of the package environment (.venv, made by setup.bat).
rem Run by double-clicking, or from a terminal:  run_all.bat
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo no environment found: run setup.bat first
    pause
    exit /b 1
)
.venv\Scripts\python run_all.py
pause
