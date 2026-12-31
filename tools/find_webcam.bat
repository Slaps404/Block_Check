@echo off
REM Find which webcam sees the slide and save it for this PC.
cd /d "%~dp0.."
venv\Scripts\python.exe tools\capture\find_webcam.py %*
pause
