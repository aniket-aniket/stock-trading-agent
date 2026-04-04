@echo off
:: Remove all watchdog scheduled tasks
echo Removing watchdog tasks...
schtasks /Delete /TN "StockTradingWatchdog" /F >NUL 2>&1
schtasks /Delete /TN "StockTradingWatchdog_Login" /F >NUL 2>&1
schtasks /Delete /TN "StockTradingWatchdog_Repeat" /F >NUL 2>&1
echo Done. Watchdog uninstalled.
pause
