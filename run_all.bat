@echo off
setlocal
if exist "D:\Anaconda\envs\pytorch\python.exe" (
    "D:\Anaconda\envs\pytorch\python.exe" -B -u "%~dp0run_experiments.py" %*
) else (
    python -B -u "%~dp0run_experiments.py" %*
)
set "RUN_EXIT=%ERRORLEVEL%"
echo.
echo Experiment runner exited with code %RUN_EXIT%.
pause
exit /b %RUN_EXIT%
