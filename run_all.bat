@echo off
setlocal
if defined GTCC_MDA_PYTHON (
    "%GTCC_MDA_PYTHON%" -B -u "%~dp0run_experiments.py" %*
) else (
    python -B -u "%~dp0run_experiments.py" %*
)
set "RUN_EXIT=%ERRORLEVEL%"
echo.
echo Experiment runner exited with code %RUN_EXIT%.
pause
exit /b %RUN_EXIT%
