@echo off
setlocal
rem Launch from any directory; preserve quoted CLI arguments.
set "SCRIPT=%~dp0confirm_tool.py"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%SCRIPT%" %*
    goto :done
)
if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\python.exe" (
        "%CONDA_PREFIX%\python.exe" "%SCRIPT%" %*
        goto :done
    )
)
where py >nul 2>&1
if not errorlevel 1 (
    py -3 "%SCRIPT%" %*
    goto :done
)
where python >nul 2>&1
if not errorlevel 1 (
    python "%SCRIPT%" %*
    goto :done
)
echo Python 3.10+ was not found. Install Python or activate your Conda environment.
pause
exit /b 1
:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo Launch failed. Run setup.bat or install requirements.txt in your Python environment.
    pause
)
exit /b %RC%
