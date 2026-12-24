@echo off
cd /d "%~dp0"
python launch.py --lang en %*
if errorlevel 1 pause
