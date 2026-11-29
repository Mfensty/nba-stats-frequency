@echo off
REM Nightly update for NBA Statistics Frequency
cd /d "%~dp0"
python update_site.py
