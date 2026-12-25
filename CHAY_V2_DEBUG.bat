@echo off
setlocal
cd /d "%~dp0"
set "V2_PY=build_offline\stage\ReviewVideoPro_V2\runtime\python\python.exe"
if not exist "%V2_PY%" set "V2_PY=runtime\python\python.exe"
if not exist "%V2_PY%" set "V2_PY=runtime\venv\Scripts\python.exe"
if exist "%V2_PY%" (
    "%V2_PY%" -B -X utf8 app_v2.py
) else (
    python -B -X utf8 app_v2.py
)
if errorlevel 1 pause
