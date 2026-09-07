@echo off
cd /d "%~dp0"
if not exist ".venv-ai\Scripts\python.exe" (
    echo AI environment is missing. See AI_TRAINING_STATUS.md.
    pause
    exit /b 1
)
if not exist "models\opusclip_yolo11n.pt" (
    echo Trained weights are missing. See AI_TRAINING_STATUS.md.
    pause
    exit /b 1
)
".venv-ai\Scripts\python.exe" main.py --gui --model "models\opusclip_yolo11n.pt" --device 0 --backend lama --lossless-intermediates
pause
