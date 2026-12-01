@echo off
rem Booth setup before the demo: measures the speaker path (14 s test sound), builds the table,
rem then asks you to play the sound once. Run again after power-up or after anything was moved.
rem   demo_setup.bat          -> COM6
rem   demo_setup.bat COM7     -> another port
setlocal
set "PORT=%~1"
if "%PORT%"=="" set "PORT=COM6"
set "PY=%USERPROFILE%\.venvs\manner\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
cd /d "%~dp0firmware_anc\trial"
"%PY%" run_takes_anc.py --port %PORT% --listen --q actual %2 %3 %4 %5 %6 %7 %8 %9
