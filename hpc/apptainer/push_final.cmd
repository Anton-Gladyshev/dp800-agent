@echo off
rem Run from the project root after completing every planned trial and effort log.
if "%DP800_BASH%"=="" set "DP800_BASH=C:\Program Files\Git\bin\bash.exe"
"%DP800_BASH%" "%~dp0..\push_final.sh" %*
