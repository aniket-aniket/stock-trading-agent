@echo off
:: Stock Trading Agent - Auto-start script
:: This script is called by Windows Task Scheduler on login/restart
:: It prevents duplicate instances and starts the scheduler + analysis agent

title Stock Trading Agent

:: Set working directory
cd /d "C:\Users\gyan_\projects\stock-trading-agent"

:: Check if already running (prevent duplicates)
tasklist /FI "WINDOWTITLE eq Stock Trading Agent - Scheduler" 2>NUL | find /I "python.exe" >NUL
if %ERRORLEVEL% == 0 (
    echo [%date% %time%] Scheduler already running - skipping startup >> logs\autostart.log
    exit /b 0
)

:: Log startup
echo [%date% %time%] Auto-starting Stock Trading Agent... >> logs\autostart.log

:: Ensure logs directory exists
if not exist logs mkdir logs

:: Start the scheduler (which also starts the analysis agent)
echo [%date% %time%] Starting scheduler... >> logs\autostart.log
python scheduler.py >> logs\autostart.log 2>&1

:: If scheduler exits (crash), log it and wait before retry
echo [%date% %time%] Scheduler exited. >> logs\autostart.log
