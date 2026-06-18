@echo off
setlocal

cd /d "%~dp0"

echo [1/5] Checking Python...
where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH. Please install Python 3.10+ and rerun this file.
    exit /b 1
)

echo [2/5] Creating virtual environment...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

echo [3/5] Installing dependencies...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 exit /b 1
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo [4/5] Running full base pipeline...
python scripts\run_full_base_pipeline.py
if errorlevel 1 exit /b 1

echo [5/5] Done.
echo Results are in outputs\summary\FULL_BASE_RUN_REPORT.md
endlocal
