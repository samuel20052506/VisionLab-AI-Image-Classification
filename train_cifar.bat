@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Create a virtual environment and install requirements.txt first. See README.md.
  pause
  exit /b 1
)
.venv\Scripts\python.exe train_cifar.py --epochs 20
pause
