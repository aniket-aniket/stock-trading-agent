@echo off
:: Install the watchdog as a Windows Task Scheduler task.
:: Run this ONCE as Administrator. It creates a task that:
::   1. Runs at system boot
::   2. Runs at user login
::   3. Repeats every 5 minutes indefinitely
::
:: The watchdog checks if scheduler.py is alive and restarts it if not.

echo ============================================================
echo   Stock Trading Agent - Watchdog Installer
echo ============================================================
echo.

set PYTHON="C:\Program Files\Python313\python.exe"
set WATCHDOG="C:\Users\gyan_\projects\stock-trading-agent\watchdog.py"
set WORKDIR="C:\Users\gyan_\projects\stock-trading-agent"
set TASK_NAME=StockTradingWatchdog

:: Delete existing task if it exists (clean install)
schtasks /Delete /TN "%TASK_NAME%" /F >NUL 2>&1

:: Create the task with multiple triggers:
::   - At startup (ONSTART)
::   - At logon (ONLOGON)
::   - Repeat every 5 minutes for an indefinite duration
schtasks /Create /TN "%TASK_NAME%" ^
  /TR "%PYTHON% %WATCHDOG%" ^
  /SC ONSTART ^
  /RL HIGHEST ^
  /F

:: Add logon trigger
schtasks /Create /TN "%TASK_NAME%_Login" ^
  /TR "%PYTHON% %WATCHDOG%" ^
  /SC ONLOGON ^
  /F

:: Add repeating trigger (every 5 minutes)
schtasks /Create /TN "%TASK_NAME%_Repeat" ^
  /TR "%PYTHON% %WATCHDOG%" ^
  /SC MINUTE /MO 5 ^
  /F

echo.
echo ============================================================
echo   Installation complete!
echo ============================================================
echo.
echo   Created 3 scheduled tasks:
echo     %TASK_NAME%          - runs at system boot
echo     %TASK_NAME%_Login    - runs at user login
echo     %TASK_NAME%_Repeat   - runs every 5 minutes
echo.
echo   The watchdog will ensure scheduler.py is ALWAYS running.
echo   To uninstall, run: uninstall_watchdog.bat
echo.
pause
