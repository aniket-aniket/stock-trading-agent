@echo off
:: Stock Trading Agent - Resilient auto-start with crash recovery
:: Restarts the scheduler if it crashes, with a 30-second cooldown
:: Called by Windows Task Scheduler on login/restart

title Stock Trading Agent - Scheduler

cd /d "C:\Users\gyan_\projects\stock-trading-agent"
if not exist logs mkdir logs

echo ============================================================ >> logs\autostart.log
echo [%date% %time%] Stock Trading Agent starting (resilient mode) >> logs\autostart.log
echo ============================================================ >> logs\autostart.log

:loop
echo [%date% %time%] Starting scheduler... >> logs\autostart.log

python scheduler.py

echo [%date% %time%] Scheduler exited with code %ERRORLEVEL% >> logs\autostart.log
echo [%date% %time%] Restarting in 30 seconds... >> logs\autostart.log

:: Wait 30 seconds before restart (prevent tight crash loop)
timeout /t 30 /nobreak > NUL

goto loop
