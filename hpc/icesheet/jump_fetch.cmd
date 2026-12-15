@echo off
rem Windows entry point for the agent's fetch_runner. See jump_fetch.sh.
if "%DP800_BASH%"=="" set "DP800_BASH=C:\Program Files\Git\bin\bash.exe"
"%DP800_BASH%" "%~dp0jump_fetch.sh" %*
