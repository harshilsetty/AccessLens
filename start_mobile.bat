@echo off
REM AccessLens - Mobile Companion & Hybrid Launcher

echo ================================================
echo   AccessLens v2.0 - Mobile Companion Launcher
echo ================================================
echo.

for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4 Address"') do set LOCAL_IP=%%a
set LOCAL_IP=%LOCAL_IP:~1%

echo PC LAN IP Address: %LOCAL_IP%
echo.
echo NOTE: When running the AccessLens Studio Dashboard (streamlit run dashboard.py),
echo enable "Mobile Companion" in the sidebar to host the companion page + QR code
echo automatically over the built-in server (no external HTTP server required).
echo.
set /p CAMERA_URL="Enter camera index (e.g. 0) or IP/RTSP stream URL: "
echo.
echo Starting AccessLens CLI with Mobile WebSocket Companion on port 8765...
echo Open http://%LOCAL_IP%:8000/mobile.html on your phone (serving static assets)...
start "AccessLens Static HTTP" cmd /k "cd /d %~dp0 && python -m http.server 8000"
timeout /t 1 /nobreak >nul
.venv\Scripts\python.exe src\main.py --camera %CAMERA_URL% --yolo yolov8n.pt --output outputs\mobile_session.mp4 --mobile
pause
