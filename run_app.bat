@echo off
title EEG App - Launcher
echo ==========================================
echo Initializing EEG App...
echo ==========================================

echo [TEST] Checking if Windows can find Python...
python --version
if errorlevel 1 goto nopython

echo [1/3] Creating virtual environment (this might take a minute)...
IF NOT EXIST "venv" (
    python -m venv venv
)
if errorlevel 1 goto error_venv

echo [2/3] Activating virtual environment...
call venv\Scripts\activate
if errorlevel 1 goto error_act

echo [3/3] Installing libraries from requirements.txt...
pip install -r requirements.txt
if errorlevel 1 goto error_pip

echo.
echo Done! Launching the application...
streamlit run app.py
pause
exit

:nopython
echo.
echo [CRITICAL ERROR] Windows cannot find Python!
echo If you are using Anaconda, it might not be added to your system PATH.
echo SOLUTION: 
echo 1. Open "Anaconda Prompt" from your Start menu.
echo 2. Type: cd "path\to\this\folder"
echo 3. Type: run_app.bat and press Enter.
echo (Or install standard Python from python.org and check "Add Python to PATH")
pause
exit

:error_venv
echo [ERROR] Failed to create the virtual environment (venv).
pause
exit

:error_act
echo [ERROR] Failed to activate the virtual environment.
pause
exit

:error_pip
echo [ERROR] Failed to install libraries. Please ensure requirements.txt is in this folder.
pause
exit