@echo off
title PS03 Adaptive Traffic Signal Simulator
cd /d "%~dp0"
echo ========================================================
echo  PS03 Adaptive Traffic Signal Simulator
echo  Algorithm files:
echo    1. algorithm_1_best.py   (Time-of-Day Adaptive Algorithm)
echo    2. algorithm_2_custom.py (Adaptive Green Wave Algorithm)
echo    3. algorithm_3_custom.py (Blank - Your Algorithm 3)
echo ========================================================
python run.py %*
if errorlevel 1 (
    echo.
    echo Could not start the simulator. Ensure Python 3 is installed.
    pause
)
