import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import main


class FakeCapture:
    def __init__(self, _source):
        self.frames = [np.zeros((90, 300, 3), dtype=np.uint8)]

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == main.cv2.CAP_PROP_FRAME_WIDTH:
            return 300
        if prop == main.cv2.CAP_PROP_FRAME_HEIGHT:
            return 90
        if prop == main.cv2.CAP_PROP_FPS:
            return 25
        return 0

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        pass


class FakeWriter:
    def __init__(self, *_args):
        self.frames = []

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(frame)

    def release(self):
        pass


class FakeDetector:
    model = type('Model', (), {'names': {0: 'chair'}})()

    def __init__(self, **_kwargs):
        pass

    def detect(self, _frame):
        return [[100, 20, 200, 89, 0.95, 0]]


class FakeTracker:
    def __init__(self, **_kwargs):
        pass

    def update(self, _detections, _frame_index):
        return []


class FakeDepth:
    def estimate(self, frame, _boxes):
        depth = np.full(frame.shape[:2], 1, dtype=np.float32)
        depth[20:89, 100:200] = 100
        return depth


class FakeSpeaker:
    def __init__(self):
        self.calls = []
        self.stopped = False

    def speak(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return True

    def status(self):
        return {
            'state': 'ready',
            'last_spoken': self.calls[-1][0] if self.calls else None,
            'last_spoken_priority': (
                self.calls[-1][1]['priority'] if self.calls else None
            ),
            'queued': 0,
            'error': None,
        }

    def stop(self):
        self.stopped = True


def test_process_submits_real_spatial_alert_to_async_speaker(
    monkeypatch, tmp_path
):
    writer = FakeWriter()
    monkeypatch.setattr(main, 'YoloDetector', FakeDetector)
    monkeypatch.setattr(main, 'TrackerManager', FakeTracker)
    monkeypatch.setattr(main, 'DepthEstimator', FakeDepth)
    monkeypatch.setattr(main.cv2, 'VideoCapture', FakeCapture)
    monkeypatch.setattr(main.cv2, 'VideoWriter', lambda *args: writer)
    monkeypatch.setattr(main.cv2, 'VideoWriter_fourcc', lambda *_args: 0)
    monkeypatch.setattr(main.cv2, 'destroyAllWindows', lambda: None)
    speaker = FakeSpeaker()
    output = tmp_path / 'result.mp4'

    main.process(
        'unused.mp4',
        'unused.pt',
        str(output),
        no_show=True,
        speech_enabled=True,
        speech_volume=75,
        speech_rate=-1,
        audio_worker=speaker,
    )

    entries = [
        json.loads(line)
        for line in (tmp_path / 'output_log.jsonl').read_text().splitlines()
    ]
    assert len(writer.frames) == 1
    assert len(speaker.calls) == 1
    assert speaker.calls[0][1]['priority'] == 90
    assert speaker.calls[0][1]['volume'] == 75
    assert speaker.calls[0][1]['rate'] == -1
    assert entries[0]['audio_alert']['category'] == 'HIGH'
    assert entries[0]['audio_status']['last_alert'] == speaker.calls[0][0]
    assert speaker.stopped
