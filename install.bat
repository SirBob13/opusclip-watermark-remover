@echo off
setlocal
where py >nul 2>&1 || (echo Python 3.11+ was not found. Install it from https://python.org & exit /b 1)
py -3 -m venv .venv || exit /b 1
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || exit /b 1
echo.
ffmpeg -version >nul 2>&1 && echo FFmpeg: found || echo FFmpeg: NOT found. Install via: winget install Gyan.FFmpeg
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>nul || echo PyTorch optional; install requirements-gpu.txt for GPU/model backends.
echo.
echo Ready. Run: run.bat
endlocal
