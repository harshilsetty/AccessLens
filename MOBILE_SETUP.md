# AccessLens Mobile Companion Guide

Connect an Android or iOS smartphone on the same Wi-Fi network as a remote voice guidance HUD, haptic alert receiver, video viewer, and gyroscope sensor source.

---

## Recommended Workflow (via Studio Dashboard)

1. Launch AccessLens on your host machine:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard.py
   ```
2. Expand **Mobile Companion** in the left sidebar and enable **Enable Mobile WebSocket Server**.
3. Choose a **Webcam**, **Video file**, or **IP / RTSP Stream** and click **Start**.
4. A LAN URL (`http://<PC_IP>:<port>/mobile`) and a scannable **QR code** automatically appear in the sidebar.
5. Scan the QR code with your phone camera (on the same Wi-Fi network):
   - No manual IP editing or external HTTP server is required — AccessLens injects the live WebSocket and MJPEG stream ports into `/mobile`.
   - Tap **Test Audio** / **Enable Gyro** on mobile browsers (iOS Safari requires a user tap for Web Speech synthesis and `DeviceOrientationEvent` permissions).
   - Use **Show Live Video Feed**, **Pause / Resume**, and **Mute / Unmute** directly from the phone.

---

## CLI Workflow (`src/main.py --mobile`)

```powershell
.\.venv\Scripts\python.exe src\main.py --camera http://192.168.1.100:8080/video --yolo yolov8n.pt --output outputs\mobile_out.mp4 --mobile
```

When using the CLI without the built-in HTTP dashboard server, you can serve static files via `start_mobile.bat` (`python -m http.server 8000`) and open `http://<PC_IP>:8000/mobile.html`.

---

## Troubleshooting

- **Phone cannot reach the PC URL**: Verify both devices are on the same local subnet (not isolated guest Wi-Fi) and allow Python through Windows Defender Firewall for inbound TCP ports `8501`, `8765`, and ephemeral HTTP ports.
- **No Web Speech voice on phone**: Ensure media volume is turned up and tap **Test Audio** once after opening the page to unlock browser audio autoplay.
- **Screen locks during walking tests**: Keep the AccessLens Mobile Companion tab in the foreground; Screen Wake Lock is requested automatically where supported.
