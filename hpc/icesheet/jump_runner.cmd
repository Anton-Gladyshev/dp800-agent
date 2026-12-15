@echo off
rem Windows entry point for --runner. Python cannot execute .sh files directly, so call Git Bash.
rem Set DP800_BASH if Git Bash is not in the default location.
if "%DP800_BASH%"=="" set "DP800_BASH=C:\Program Files\Git\bin\bash.exe"
"%DP800_BASH%" "%~dp0jump_runner.sh" %*
