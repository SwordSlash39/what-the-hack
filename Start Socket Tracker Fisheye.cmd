@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".venv\socket-tracker-ready" goto setup
goto launch

:setup
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
if errorlevel 1 goto failed

:launch
echo Loading Socket Tracker Fisheye...
".venv\Scripts\python.exe" -c "from detectors import load_runtime; load_runtime(); from fisheye_app import run; raise SystemExit(run())"
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo.
echo Socket Tracker Fisheye could not start. See the message above.
pause
popd
exit /b 1
