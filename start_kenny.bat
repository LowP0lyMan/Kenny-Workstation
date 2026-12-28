@echo off
setlocal
cd /d "%~dp0"

set "PYTHONUTF8=1"

if /i "%~1"=="--console" (
    shift
    goto :console_mode
)

if exist "%~dp0start_kenny_silent.vbs" (
    start "" wscript.exe //nologo "%~dp0start_kenny_silent.vbs" %*
    exit /b 0
)

:console_mode
set "KENNY_PYTHON="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "KENNY_PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -c "import sys; print(sys.executable)" > "%TEMP%\kenny_py.txt" 2>nul
        if not errorlevel 1 (
            set /p KENNY_PYTHON=<"%TEMP%\kenny_py.txt"
        )
        del /q "%TEMP%\kenny_py.txt" 2>nul
    )
)

if "%KENNY_PYTHON%"=="" (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if "%KENNY_PYTHON%"=="" set "KENNY_PYTHON=%%P"
    )
)

if "%KENNY_PYTHON%"=="" (
    echo [ERROR] Python 3 interpreter not found. Install Python 3.11+ or create a .venv in this folder.
    pause
    exit /b 1
)

echo Starting Kenny AI Agent Environment (%KENNY_PYTHON%)...
"%KENNY_PYTHON%" "%~dp0run.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Kenny exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
