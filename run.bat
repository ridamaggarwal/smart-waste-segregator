@echo off
REM One-click launcher for the Smart Waste Segregator demo.
cd /d "%~dp0"
set TF_CPP_MIN_LOG_LEVEL=2
set TF_ENABLE_ONEDNN_OPTS=0

echo ==================================================
echo   Smart Waste Segregator
echo   Loading the AI model (~10 seconds)...
echo   A browser will open at http://127.0.0.1:5000
echo   Keep this window open. Close it to stop the app.
echo ==================================================

REM Open the browser after a short delay (waits for the model to load).
start "" /min cmd /c "ping 127.0.0.1 -n 12 >nul & start "" http://127.0.0.1:5000"

py app.py
pause
