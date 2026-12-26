import asyncio
import json
from pathlib import Path
import sys
import time

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mobile_server import MobileServer


def test_mobile_server_multi_client_broadcast_and_gyro():
    controls = []
    server = MobileServer(
        host='127.0.0.1',
        port=0,
        control_callback=lambda payload: controls.append(payload),
    )
    port = server.start(wait_timeout=3.0)
    assert port > 0

    async def exercise():
        uri = f'ws://127.0.0.1:{port}'
        async with websockets.connect(uri) as ws1, websockets.connect(uri) as ws2:
            # Wait briefly for server registration
            deadline = time.time() + 2.0
            while server.status()['connected_clients'] < 2 and time.time() < deadline:
                await asyncio.sleep(0.02)
            assert server.is_connected()
            assert server.status()['connected_clients'] == 2

            assert server.send_audio_command('Obstacle ahead', urgency=0.9, side='CENTRE', priority='HIGH')
            assert server.broadcast_scene({'preferred_direction': 'LEFT', 'scene_risk': 'HIGH', 'object_count': 1})

            msgs1 = [json.loads(await asyncio.wait_for(ws1.recv(), timeout=2.0)) for _ in range(2)]
            msgs2 = [json.loads(await asyncio.wait_for(ws2.recv(), timeout=2.0)) for _ in range(2)]
            assert [m['type'] for m in msgs1] == ['audio', 'scene']
            assert [m['type'] for m in msgs2] == ['audio', 'scene']
            assert msgs1[0]['text'] == 'Obstacle ahead'
            assert msgs2[1]['preferred_direction'] == 'LEFT'

            await ws1.send(json.dumps({'type': 'gyro', 'roll': 10.0, 'pitch': -5.0, 'yaw': 90.0}))
            await ws2.send(json.dumps({'type': 'control', 'action': 'pause'}))
            await asyncio.sleep(0.08)

    try:
        asyncio.run(exercise())
        avg = server.get_gyro_average()
        assert avg['roll'] == 10.0
        assert avg['pitch'] == -5.0
        assert avg['yaw'] == 90.0
        assert controls == [{'type': 'control', 'action': 'pause'}]
    finally:
        server.stop(timeout=3.0)
        assert not server.is_running()


def test_mobile_server_websocket_video_frame_ingestion():
    import base64
    import cv2
    import numpy as np

    def make_jpeg(bgr):
        img = np.zeros((40, 60, 3), dtype=np.uint8)
        img[:, :] = bgr
        ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        assert ok
        return buf.tobytes()

    server = MobileServer(host='127.0.0.1', port=0)
    port = server.start(wait_timeout=3.0)
    assert port > 0
    assert server.has_video_frame() is False
    assert server.status()['has_video'] is False
    assert server.status()['video_frames_received'] == 0

    blue_jpeg = make_jpeg((255, 0, 0))
    green_jpeg = make_jpeg((0, 255, 0))

    async def exercise():
        uri = f'ws://127.0.0.1:{port}'
        async with websockets.connect(uri) as ws:
            # 1. Binary JPEG WebSocket frame (zero base64 overhead)
            await ws.send(blue_jpeg)
            seq1, frame1 = await asyncio.to_thread(server.wait_for_frame, 0, 2.0)
            assert seq1 == 1
            assert isinstance(frame1, np.ndarray)
            assert frame1.shape == (40, 60, 3)
            assert frame1.dtype == np.uint8
            mean1 = frame1.mean(axis=(0, 1))
            assert mean1[0] > 200 and mean1[1] < 30 and mean1[2] < 30

            # 2. Base64 JSON fallback frame
            b64_payload = base64.b64encode(green_jpeg).decode('ascii')
            await ws.send(json.dumps({'type': 'frame', 'data': b64_payload}))
            seq2, frame2 = await asyncio.to_thread(server.wait_for_frame, seq1, 2.0)
            assert seq2 == 2
            assert isinstance(frame2, np.ndarray)
            assert frame2.shape == (40, 60, 3)
            assert frame2.dtype == np.uint8
            mean2 = frame2.mean(axis=(0, 1))
            assert mean2[1] > 200 and mean2[0] < 30 and mean2[2] < 30

    try:
        asyncio.run(exercise())
        assert server.has_video_frame() is True
        st = server.status()
        assert st['has_video'] is True
        assert st['video_frames_received'] == 2
    finally:
        server.stop(timeout=3.0)
        assert not server.is_running()
