@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   3-Cam Multi-Object Tracker PoC (Windows Pure-CPU Launcher)
echo ============================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python 3.10+ not found in PATH.
        pause
        exit /b 1
    )
)

echo [2/3] Installing / verifying pure-CPU dependencies ...
.venv\Scripts\python.exe -m pip install --upgrade pip >nul
.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt

set CONFIG_PATH=%1
if "%CONFIG_PATH%"=="" set CONFIG_PATH=config\track_15m_3cam_sim.yaml

echo [3/3] Starting Web Dashboard on http://127.0.0.1:8080 ...
echo       Config: %CONFIG_PATH%
.venv\Scripts\python.exe -m src.web.server --config "%CONFIG_PATH%" --host 0.0.0.0 --port 8080
pause
