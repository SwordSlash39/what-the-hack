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
".venv\Scripts\python.exe" "%~dp0app.py"
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo.
echo Socket Tracker could not start. See the message above.
pause
popd
exit /b 1
