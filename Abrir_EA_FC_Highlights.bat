@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo No encuentro .venv\Scripts\pythonw.exe.
    echo Configura primero el entorno virtual del proyecto.
    pause
    exit /b 1
)

start "EA FC 27 Automatic Highlights" ".venv\Scripts\pythonw.exe" -m football_highlights.gui
