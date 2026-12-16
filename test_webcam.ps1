# AccessLens Quick Webcam Test
Write-Host "================================================" -ForegroundColor Cyan
Write-Host "   AccessLens - Quick Webcam CLI Test" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

$PythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot "outputs") | Out-Null
Write-Host "Starting webcam capture (camera 0) using $PythonExe..." -ForegroundColor Yellow
Write-Host "Press 'q' in the preview window to stop, or 'm' to toggle speech." -ForegroundColor Yellow
Write-Host ""

& $PythonExe (Join-Path $PSScriptRoot "src\main.py") --camera 0 --yolo yolov8n.pt --output outputs\test_webcam.mp4
