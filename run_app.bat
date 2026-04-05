@echo off
setlocal enabledelayedexpansion

echo ========================================
echo   Insect Detection System - Startup
echo ========================================
echo.

REM Get the directory where this script is located
cd /d "%~dp0"

set "PYTHON_EXE="
set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"

if exist "%VENV_PYTHON%" (
    set "PYTHON_EXE=%VENV_PYTHON%"
) else (
    for %%I in (python) do set "PYTHON_EXE=%%~$PATH:I"
)

REM Check if Python is installed
"%PYTHON_EXE%" --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH!
    echo Please install Python from: https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

REM Check for required files
if not exist "app.py" (
    echo ERROR: app.py not found!
    echo Make sure you have all project files in this folder.
    pause
    exit /b 1
)

if not exist "sigmoid.pt" (
    echo ERROR: sigmoid.pt model file not found!
    echo Please ensure the YOLO model file is in this folder.
    pause
    exit /b 1
)

if not exist "templates\index.html" (
    echo ERROR: templates\index.html not found!
    echo Please ensure the templates folder exists.
    pause
    exit /b 1
)

REM Check for virtual environment
if exist ".venv\Scripts\activate.bat" (
    echo [1/3] Activating virtual environment...
    call ".venv\Scripts\activate.bat"
    set "PYTHON_EXE=%VENV_PYTHON%"
) else (
    echo [1/3] Creating virtual environment - first time setup...
    echo This may take a few minutes...
    "%PYTHON_EXE%" -m venv .venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment!
        pause
        exit /b 1
    )
    call ".venv\Scripts\activate.bat"
    set "PYTHON_EXE=%VENV_PYTHON%"
    
    REM Install requirements on first run
    if exist "requirements.txt" (
        echo [2/3] Installing required packages...
        echo This may take a few minutes on first run...
        "%PYTHON_EXE%" -m pip install --upgrade pip
        "%PYTHON_EXE%" -m pip install -r requirements.txt
        if errorlevel 1 (
            echo ERROR: Failed to install dependencies!
            echo Try running: pip install -r requirements.txt
            pause
            exit /b 1
        )
    )
)

REM Update packages if venv exists
if exist ".venv" (
    if exist "requirements.txt" (
        echo [2/3] Checking dependencies...
        "%PYTHON_EXE%" -m pip install -q -r requirements.txt 2>nul
    )
)

REM Run the Flask app
echo [3/3] Starting Flask application...
echo.
echo ========================================
echo   Server is running!
echo   Open your browser to:
echo   http://127.0.0.1:5000
echo ========================================
echo.
echo Press Ctrl+C to stop the server
echo.

"%PYTHON_EXE%" app.py

echo.
echo Server stopped.
pause
