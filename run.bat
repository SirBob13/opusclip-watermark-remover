@echo off
cd /d "%~dp0"
if exist ".venv-ai\Scripts\python.exe" if exist "models\opusclip_yolo11n.pt" (
    ".venv-ai\Scripts\python.exe" main.py --gui --model "models\opusclip_yolo11n.pt" --device 0
) else (
    call .venv\Scripts\activate.bat 2>nul
    python main.py --gui
)
pause
