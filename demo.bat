@echo off
rem Manner demo screen (3-graph screen). Board: firmware_anc image built_20261130c.
rem   demo.bat            -> COM6
rem   demo.bat COM7       -> another port
rem   demo.bat COM6 --speaker-off   (extra options are passed to demo_scope.py)
setlocal
set "PORT=%~1"
if "%PORT%"=="" set "PORT=COM6"
set "PY=%USERPROFILE%\.venvs\manner\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
cd /d "%~dp0detector"
"%PY%" demo_scope.py --port %PORT% --mask-clip nature_mask_low3.json --mask-db 6.1 --cancel-at-lock --hold 2 --simple --record %2 %3 %4 %5 %6 %7 %8 %9
