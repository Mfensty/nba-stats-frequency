@echo off
REM Nightly update for StatterGram (NBA + NFL)
cd /d "%~dp0"
python update_site.py
