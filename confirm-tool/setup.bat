@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 goto :fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -c "import tkinter, cv2, numpy, PIL; print('Dependencies OK')"
if errorlevel 1 goto :fail
echo Setup complete. Double-click run.bat.
pause
exit /b 0
:fail
echo Setup failed. Install Python 3.10+ with Tcl/Tk and try again.
pause
exit /b 1
