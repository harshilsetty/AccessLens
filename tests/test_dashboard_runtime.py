import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dashboard_runtime import DashboardRuntime
from audio_guidance import AudioConfig, AudioGuidance


class FakeCapture:
    def __init__(self, _source, fail=False):
        self.fail = fail
        self.frames = [np.zeros((90, 300, 3), dtype=np.uint8)]
        self.released = False

    def isOpened(self):
        return not self.fail

    def read(self):
        if self.frames:
            return True, self.frames.pop()
        return False, None

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, **_kwargs):
        self.device = 'cpu'
        self.model = type('Model', (), {'names': {0: 'chair'}})()

    def detect(self, _frame):
        return [[100, 20, 200, 89, 0.95, 0]]


class FakeTracker:
    def __init__(self, **_kwargs):
        pass

    def update(self, _detections, _frame_index):
        return []


class FakeDepth:
    device = 'cpu'

    def estimate(self, frame, _boxes):
        depth = np.ones(frame.shape[:2], dtype=np.float32)
        depth[20:89, 100:200] = 100
        return depth


class FakeSpeaker:
    def __init__(self):
        self.calls = []
        self.stopped = False
        self.muted = False

    def speak(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return True

    def status(self):
        return {
            'state': 'stopped' if self.stopped else 'ready',
            'last_spoken': self.calls[-1][0] if self.calls else None,
            'last_spoken_priority': (
                self.calls[-1][1]['priority'] if self.calls else None
            ),
            'queued': 0,
            'error': None,
        }

    def set_muted(self, muted):
        self.muted = muted

    def stop(self):
        self.stopped = True


def build_runtime(capture, speaker):
    return DashboardRuntime(
        source='clip.mp4',
        audio_volume=75,
        audio_rate=-1,
        detector_factory=FakeDetector,
        tracker_factory=FakeTracker,
        depth_factory=FakeDepth,
        speaker_factory=lambda: speaker,
        capture_factory=lambda _source: capture,
    )


def wait_for_thread(runtime):
    runtime._thread.join(timeout=3)
    assert not runtime._thread.is_alive()


def test_runtime_publishes_actual_scene_frame_devices_and_events():
    capture = FakeCapture(0)
    speaker = FakeSpeaker()
    runtime = build_runtime(capture, speaker)

    assert runtime.start()
    wait_for_thread(runtime)
    snapshot = runtime.snapshot()

    assert snapshot['state'] == 'stopped'
    assert snapshot['frame'].shape == (90, 300, 3)
    assert snapshot['scene']['objects'][0]['risk_level'] == 'HIGH'
    assert snapshot['device_status']['yolo'] == 'cpu'
    assert snapshot['device_status']['depth'] == 'cpu'
    assert isinstance(snapshot['device_status']['cuda_available'], bool)
    assert snapshot['frame_count'] == 1
    assert snapshot['events'][0]['object'] == 'chair'
    assert snapshot['events'][0]['risk'] == 'HIGH'
    assert snapshot['audio_status']['state'] == 'STOPPED'
    assert snapshot['audio_status']['queued'] == 0
    assert speaker.calls[0][1]['volume'] == 75
    assert speaker.calls[0][1]['rate'] == -1
    assert speaker.stopped
    assert capture.released


def test_audio_controls_mute_and_update_actual_guidance():
    speaker = FakeSpeaker()
    runtime = build_runtime(FakeCapture(0), speaker)
    runtime._audio_guidance = AudioGuidance(speaker, AudioConfig())

    status = runtime.set_audio_controls(
        enabled=False,
        volume=50,
        rate=3,
    )

    assert speaker.muted
    assert status['enabled'] is False
    assert status['state'] == 'MUTED'
    assert runtime._audio_guidance.config.volume == 50
    assert runtime._audio_guidance.config.rate == 3


def test_capture_failure_is_visible_and_worker_is_stopped():
    capture = FakeCapture(0, fail=True)
    speaker = FakeSpeaker()
    runtime = build_runtime(capture, speaker)

    runtime.start()
    wait_for_thread(runtime)

    snapshot = runtime.snapshot()
    assert snapshot['state'] == 'error'
    assert 'Cannot open selected source' in snapshot['error']
    assert speaker.stopped
    assert capture.released


def test_missing_video_path_is_reported_by_opencv(tmp_path):
    speaker = FakeSpeaker()
    runtime = DashboardRuntime(
        source=str(tmp_path / 'missing-video.mp4'),
        detector_factory=FakeDetector,
        tracker_factory=FakeTracker,
        depth_factory=FakeDepth,
        speaker_factory=lambda: speaker,
        capture_factory=cv2.VideoCapture,
    )

    runtime.start()
    wait_for_thread(runtime)

    snapshot = runtime.snapshot()
    assert snapshot['state'] == 'error'
    assert 'Cannot open selected source' in snapshot['error']
    assert speaker.stopped


def test_stop_releases_capture_and_reports_completion():
    capture = FakeCapture(0)
    speaker = FakeSpeaker()
    runtime = build_runtime(capture, speaker)

    runtime.start()
    assert runtime.stop(timeout=3)
    assert runtime.snapshot()['state'] == 'stopped'


def test_runtime_can_restart_with_fresh_capture_and_session_snapshot():
    captures = []
    speakers = []

    def make_capture(source):
        capture = FakeCapture(source)
        captures.append(capture)
        return capture

    def make_speaker():
        speaker = FakeSpeaker()
        speakers.append(speaker)
        return speaker

    runtime = DashboardRuntime(
        source='clip.mp4',
        detector_factory=FakeDetector,
        tracker_factory=FakeTracker,
        depth_factory=FakeDepth,
        speaker_factory=make_speaker,
        capture_factory=make_capture,
    )

    assert runtime.start()
    wait_for_thread(runtime)
    assert runtime.snapshot()['frame_count'] == 1
    assert runtime.snapshot()['events']

    assert runtime.start()
    wait_for_thread(runtime)
    snapshot = runtime.snapshot()

    assert snapshot['state'] == 'stopped'
    assert snapshot['frame_count'] == 1
    assert len(snapshot['events']) == 1
    assert len(captures) == 2
    assert all(capture.released for capture in captures)
    assert len(speakers) == 2
    assert all(speaker.stopped for speaker in speakers)


def test_webcam_index_is_passed_as_integer_to_capture_factory():
    opened_sources = []
    runtime = DashboardRuntime(
        source=2,
        capture_factory=lambda source: opened_sources.append(source),
    )

    runtime._open_capture()

    assert opened_sources == [2]


def test_runtime_pause_and_resume_updates_state():
    runtime = build_runtime(FakeCapture(0), FakeSpeaker())
    runtime._state = 'running'

    assert runtime.set_paused(True) == 'paused'
    assert runtime.snapshot(include_frame=False)['paused'] is True
    assert runtime.snapshot(include_frame=False)['state'] == 'paused'

    assert runtime.set_paused(False) == 'running'
    assert runtime.snapshot(include_frame=False)['paused'] is False
    assert runtime.snapshot(include_frame=False)['state'] == 'running'
