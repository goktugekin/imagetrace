@echo off
setlocal
cd /d "%~dp0"
set "IMAGETRACE_PYTHON=%~dp0.venv\Scripts\python.exe"
set "IMAGETRACE_MODEL_PATH="
set "IMAGETRACE_AI_MODEL_PATH="
set "IMAGETRACE_REGION_MODEL_PATH="
set "OMP_NUM_THREADS=3"
set "MKL_NUM_THREADS=3"
if exist "%IMAGETRACE_PYTHON%" goto install
py -3.13 -m venv .venv || python -m venv .venv
if errorlevel 1 goto fail
:install
if exist ".venv\installed-v4-pdf" goto startapp
"%IMAGETRACE_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo OK > ".venv\installed-v4-pdf"
:startapp
"%IMAGETRACE_PYTHON%" -B -m streamlit run app.py --server.address=127.0.0.1 --server.port=8550 --server.headless=false --browser.gatherUsageStats=false --server.fileWatcherType=none
if not errorlevel 1 exit /b 0
:fail
echo Python 3.13 x64 kurulumunu ve yukaridaki hata mesajini kontrol edin.
pause
exit /b 1
