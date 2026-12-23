@echo off
REM Find the webcam's best focus and lock its settings. Rerun anytime.
cd /d "%~dp0.."
venv\Scripts\python.exe tools\capture\webcam_focus.py %*
pause
