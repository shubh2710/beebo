@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_beebo.py
) else (
    python run_beebo.py
)
if errorlevel 1 pause
