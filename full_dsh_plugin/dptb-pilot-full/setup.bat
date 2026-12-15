@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %*
set "setup_exit=%ERRORLEVEL%"
if not defined DPTB_SETUP_NO_PAUSE pause
exit /b %setup_exit%
