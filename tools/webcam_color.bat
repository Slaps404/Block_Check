@echo off
REM Make the empty slide light look neutral white. Take the slide out first.
cd /d "%~dp0.."
venv\Scripts\python.exe tools\capture\webcam_color.py %*
pause
