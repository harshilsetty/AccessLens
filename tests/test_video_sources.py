from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mobile_server import MobileServer
from video_sources import (
    MobileCameraCapture,
    VideoSourceAdapter,
    classify_source,
    create_capture,
)


class _DummyCapture:
    def __init__(self, source, backend=None, opened=True):
        self.source = source
        self.backend = backend
        self._opened = opened
        self.props = {}
        self.released = False

    def isOpened(self):
        return self._opened and not self.released

    def set(self, prop, val):
        self.props[prop] = val
        return True

    def read(self):
        return False, None

    def release(self):
        self.released = True


def _encode_solid_bgr(height: int, width: int, bgr: tuple[int, int, int]) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = bgr
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return buf.tobytes()


def test_dual_import_safety():
    from src.video_sources import classify_source as pkg_classify
    assert pkg_classify('mobile://camera') == 'mobile'


@pytest.mark.parametrize(
    'source,expected',
    [
        ('mobile', 'mobile'),
        ('MOBILE', 'mobile'),
        ('mobile://camera', 'mobile'),
        ('  mobile://rear  ', 'mobile'),
        (0, 'webcam'),
        (2, 'webcam'),
        ('0', 'webcam'),
        ('1', 'webcam'),
        ('rtsp://user:pass@192.168.1.10:554/stream', 'stream'),
        ('http://192.168.1.50:8080/video', 'stream'),
        ('https://example.com/live.m3u8', 'stream'),
        ('data/demo.mp4', 'file'),
        (Path('recordings/sample.avi'), 'file'),
    ],
)
def test_classify_source(source, expected):
    assert classify_source(source) == expected


def test_mobile_camera_capture_latest_frame_and_stale_drop():
    server = MobileServer(host='127.0.0.1', port=0)
    cap = MobileCameraCapture(server, timeout_s=0.15)
    assert isinstance(cap, VideoSourceAdapter)
    assert cap.source_kind == 'mobile'
    assert cap.isOpened()
    assert cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) is False

    # Push 3 frames rapidly before reading: stale frames 1 and 2 must be dropped.
    assert server._ingest_jpeg_bytes(_encode_solid_bgr(48, 64, (255, 0, 0)))  # blue
    assert server._ingest_jpeg_bytes(_encode_solid_bgr(48, 64, (0, 255, 0)))  # green
    assert server._ingest_jpeg_bytes(_encode_solid_bgr(48, 64, (0, 0, 255)))  # red

    ok, frame = cap.read()
    assert ok is True
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (48, 64, 3)
    # Latest frame should be predominantly red (channel 2 highest in BGR).
    mean_bgr = frame.mean(axis=(0, 1))
    assert mean_bgr[2] > 200 and mean_bgr[0] < 30 and mean_bgr[1] < 30
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 64.0
    assert cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == 48.0

    # No newer frame pushed -> read times out cleanly.
    ok2, frame2 = cap.read()
    assert ok2 is False
    assert frame2 is None

    # Push a 4th frame -> delivered immediately.
    assert server._ingest_jpeg_bytes(_encode_solid_bgr(48, 64, (0, 255, 0)))  # green
    ok3, frame3 = cap.read()
    assert ok3 is True
    assert frame3 is not None
    mean_bgr3 = frame3.mean(axis=(0, 1))
    assert mean_bgr3[1] > 200 and mean_bgr3[0] < 30 and mean_bgr3[2] < 30

    cap.release()
    assert not cap.isOpened()


def test_mobile_camera_capture_release_unblocks_waiter_immediately():
    server = MobileServer(host='127.0.0.1', port=0)
    cap = MobileCameraCapture(server, timeout_s=5.0)
    result = {}

    def reader():
        t0 = time.monotonic()
        ok, frame = cap.read()
        result['elapsed'] = time.monotonic() - t0
        result['ok'] = ok
        result['frame'] = frame

    worker = threading.Thread(target=reader, daemon=True)
    worker.start()
    time.sleep(0.05)
    cap.release()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert result['ok'] is False
    assert result['frame'] is None
    assert result['elapsed'] < 1.0
    assert not cap.isOpened()


def test_create_capture_mobile_webcam_stream_and_file(monkeypatch):
    server = MobileServer(host='127.0.0.1', port=0)

    with pytest.raises(ValueError):
        create_capture('mobile', mobile_server=None)

    mob = create_capture('mobile://camera', mobile_server=server)
    assert isinstance(mob, MobileCameraCapture)
    assert mob.source_kind == 'mobile'
    mob.release()

    created = []

    def fake_factory(src):
        cap = _DummyCapture(src)
        created.append(cap)
        return cap

    cam = create_capture('0', capture_factory=fake_factory)
    assert cam.source == 0
    assert cam.props[cv2.CAP_PROP_BUFFERSIZE] == 1
    assert cam.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*'MJPG')
    assert cam.props[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert cam.props[cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert cam.props[cv2.CAP_PROP_FPS] == 30

    stream = create_capture('rtsp://127.0.0.1:8554/live', capture_factory=fake_factory)
    assert stream.source == 'rtsp://127.0.0.1:8554/live'
    assert stream.props[cv2.CAP_PROP_BUFFERSIZE] == 1

    file_cap = create_capture('videos/walk.mp4', capture_factory=fake_factory)
    assert file_cap.source == 'videos/walk.mp4'
    assert file_cap.props == {}

    # Verify Windows DirectShow path when capture_factory is cv2.VideoCapture
    dshow_calls = []

    def fake_cv2_vc(src, backend=None):
        dshow_calls.append((src, backend))
        return _DummyCapture(src, backend=backend, opened=True)

    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(cv2, 'VideoCapture', fake_cv2_vc)
    win_cam = create_capture(1, capture_factory=cv2.VideoCapture)
    assert dshow_calls == [(1, cv2.CAP_DSHOW)]
    assert win_cam.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*'MJPG')
