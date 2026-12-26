import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mjpeg_server import MJPEGStreamServer


def _http_get(url):
    with urllib.request.urlopen(url, timeout=3) as resp:
        return resp.status, dict(resp.headers), resp.read()


def _http_post_json(url, payload, headers=None):
    data = json.dumps(payload).encode('utf-8')
    req_headers = {'Content-Type': 'application/json', **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method='POST')
    with urllib.request.urlopen(req, timeout=3) as resp:
        return resp.status, json.loads(resp.read().decode('utf-8'))


def test_mjpeg_server_fast_bind_and_api_endpoints(tmp_path):
    mobile_html = tmp_path / 'mobile.html'
    mobile_html.write_text('<html><head><title>Test</title></head><body>ok</body></html>', encoding='utf-8')

    control_calls = []
    state_obj = {'state': 'running', 'fps': 48.0, 'frame': b'should_strip'}

    started = time.perf_counter()
    server = MJPEGStreamServer(
        host='127.0.0.1',
        port=0,
        state_provider=lambda: state_obj,
        health_provider=lambda: {'status': 'ok', 'state': state_obj['state']},
        metrics_provider=lambda fmt='prometheus': (
            {'fps': 48.0} if fmt == 'json' else '# TYPE accesslens_fps gauge\naccesslens_fps 48.0\n'
        ),
        control_handler=lambda payload: (control_calls.append(payload) or {'ok': True, 'action': payload['action']}),
        mobile_html_path=mobile_html,
        mobile_ws_port=9123,
        api_token='tok-xyz',
    )
    elapsed_bind = time.perf_counter() - started
    try:
        assert elapsed_bind < 0.75
        base = f'http://127.0.0.1:{server.port}'

        # Snapshot returns 503 before any frame is published
        with pytest.raises(urllib.error.HTTPError) as exc_503:
            _http_get(f'{base}/snapshot.jpg')
        assert exc_503.value.code == 503

        # Publish one JPEG frame
        img = np.full((60, 80, 3), 120, dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', img)
        assert ok
        server.publish(buf.tobytes())

        code, headers, body = _http_get(f'{base}/snapshot.jpg')
        assert code == 200
        assert headers.get('Content-Type') == 'image/jpeg'
        assert body[:2] == b'\xff\xd8'

        # /health
        code, _, hbody = _http_get(f'{base}/health')
        assert code == 200
        assert json.loads(hbody.decode('utf-8'))['status'] == 'ok'

        # /metrics (Prometheus & JSON)
        code, _, pbody = _http_get(f'{base}/metrics')
        assert code == 200
        assert 'accesslens_fps 48.0' in pbody.decode('utf-8')

        code, _, jbody = _http_get(f'{base}/metrics?format=json')
        assert json.loads(jbody.decode('utf-8'))['fps'] == 48.0

        # /api/state strips binary frame
        code, _, sbody = _http_get(f'{base}/api/state')
        state_json = json.loads(sbody.decode('utf-8'))
        assert state_json['fps'] == 48.0
        assert 'frame' not in state_json

        # /mobile injects ACCESSLENS_CONFIG with controlUrl and without leaking api_token
        code, _, mbody = _http_get(f'{base}/mobile')
        assert code == 200
        mbody_text = mbody.decode('utf-8')
        assert '"wsPort": 9123' in mbody_text
        assert '"controlUrl": "/api/control"' in mbody_text
        assert 'tok-xyz' not in mbody_text

        # /api/control rejects unauthorized and accepts Bearer token
        with pytest.raises(urllib.error.HTTPError) as exc_401:
            _http_post_json(f'{base}/api/control', {'action': 'pause'})
        assert exc_401.value.code == 401

        code, resp = _http_post_json(
            f'{base}/api/control',
            {'action': 'pause'},
            headers={'Authorization': 'Bearer tok-xyz'},
        )
        assert code == 200
        assert resp == {'ok': True, 'action': 'pause'}
        assert control_calls == [{'action': 'pause'}]

        # /stream.mjpg delivers multipart JPEG frames
        with urllib.request.urlopen(f'{base}/stream.mjpg', timeout=3) as stream_resp:
            chunk = stream_resp.read(256)
            assert b'--frame' in chunk
            assert b'Content-Type: image/jpeg' in chunk
    finally:
        server.stop()
