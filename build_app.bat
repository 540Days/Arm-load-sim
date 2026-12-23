@echo off
rem Build a double-click app that friends can run without Python.
rem
rem Run with: build_app.bat
rem The zip to share ends up in dist\.

setlocal
cd /d "%~dp0"

set "NAME=Arm Load Simulator"

set "VENV=.venv-build"

rem Build in its own environment with the exact versions from requirements.txt,
rem so the app never picks up whatever happens to be in .venv.
rem Those versions need Python 3.12.
if not exist %VENV%\Scripts\python.exe (
    echo Making a build environment with Python 3.12...
    py -3.12 -m venv %VENV% || (echo Install Python 3.12 first. & exit /b 1)
)

echo Installing packages...
%VENV%\Scripts\python -m pip install --quiet --upgrade pip || exit /b 1
%VENV%\Scripts\python -m pip install --quiet -r requirements.txt pyinstaller || exit /b 1

echo Building the app (takes a few minutes)...
%VENV%\Scripts\pyinstaller --noconfirm --clean --log-level WARN "%NAME%.spec" || exit /b 1

set "ZIP=dist\ArmLoadSimulator-windows.zip"
if exist "%ZIP%" del "%ZIP%"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\%NAME%' -DestinationPath '%ZIP%'" || exit /b 1

echo.
echo Done. Share this file: %ZIP%
