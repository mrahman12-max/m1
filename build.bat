@echo off
REM Build Timer.exe locally on Windows.
REM Requires Python 3.10+ installed and on PATH.

setlocal
python -m pip install --upgrade pip pyinstaller || goto :error
python -m PyInstaller --onefile --windowed --name Timer --noconfirm timer.py || goto :error

echo.
echo Build complete: dist\Timer.exe
exit /b 0

:error
echo Build failed.
exit /b 1
