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
