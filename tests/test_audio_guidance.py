import sys
import threading
import time
from types import SimpleNamespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import tts as tts_module
from audio_guidance import AudioConfig, AudioGuidance
from tts import TTSWorker


class FakeSpeaker:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def speak(self, text, **kwargs):
        if self.fail:
            raise RuntimeError('mock speech failure')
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


def scene(
    level='MEDIUM',
    zone='CENTRE',
    direction='RIGHT',
    scores=None,
    proximity='MID_RANGE_IN_FRAME',
    risk_score=0.5,
):
    return {
        'preferred_direction': direction,
        'corridor_scores': scores or {
            'LEFT': 0.35,
            'CENTRE': 0.4,
            'RIGHT': 0.8,
        },
        'objects': [{
            'class_id': 0,
            'class_name': 'chair',
            'zone': zone,
            'risk_level': level,
            'risk_score': risk_score,
            'confidence': 0.9,
            'relative_proximity': proximity,
        }],
    }


def test_high_risk_alert_has_top_priority_and_no_movement_instruction():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker)

    alert = guidance.submit(scene(
        level='HIGH',
        zone='LEFT',
        risk_score=0.9,
        proximity='NEARER_IN_FRAME',
    ))

    assert alert['category'] == 'HIGH'
    assert alert['priority'] == 90
    assert alert['message'] == (
        'Obstacle on your left. It appears relatively nearer. '
        'Please stop and assess.'
    )
    assert 'move left' not in alert['message'].lower()
    assert speaker.calls[0][1]['clear_queue'] is True


def test_medium_alert_uses_direction_only_when_corridor_score_is_clear_enough():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker)

    alert = guidance.submit(scene())

    assert 'The right side appears comparatively clearer' in alert['message']
    assert 'please reassess before moving' in alert['message']


def test_directional_phrase_is_suppressed_without_enough_score_margin():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker)
    uncertain = scene(
        scores={'LEFT': 0.60, 'CENTRE': 0.62, 'RIGHT': 0.66}
    )

    alert = guidance.submit(uncertain)

    assert alert['message'] == 'Obstacle ahead. Move cautiously.'
    assert 'clearer' not in alert['message']


def test_no_clear_path_is_immediate_and_overrides_object_alert():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker)

    alert = guidance.submit(scene(direction='NO_CLEAR_PATH'))

    assert alert['category'] == 'NO_CLEAR_PATH'
    assert alert['priority'] == 100
    assert alert['message'] == 'No clear path identified. Please stop and assess.'


def test_low_risk_uses_brief_awareness_message():
    guidance = AudioGuidance(FakeSpeaker())

    alert = guidance.submit(scene(level='LOW', zone='RIGHT'))

    assert alert['message'] == 'Object detected on your right.'
    assert alert['priority'] == 20


def test_duplicate_is_suppressed_then_refreshed_after_cooldown():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker)
    data = scene(level='MEDIUM')

    assert guidance.submit(data, now=0) is not None
    assert guidance.submit(data, now=2) is None
    assert guidance.submit(data, now=5) is not None
    assert len(speaker.calls) == 2


def test_same_message_is_suppressed_across_candidate_direction_fluctuations():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker)
    first = scene(
        direction='RIGHT',
        scores={'LEFT': 0.4, 'CENTRE': 0.39, 'RIGHT': 0.35},
    )
    changed_candidate = scene(
        direction='LEFT',
        scores={'LEFT': 0.4, 'CENTRE': 0.39, 'RIGHT': 0.35},
    )

    assert guidance.submit(first, now=0) is not None
    assert guidance.submit(changed_candidate, now=1) is None
    assert len(speaker.calls) == 1


def test_material_change_refreshes_after_minimum_gap_and_escalation_is_immediate():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker)

    assert guidance.submit(scene(level='MEDIUM'), now=0) is not None
    changed = scene(level='MEDIUM', zone='LEFT', direction='LEFT')
    assert guidance.submit(changed, now=0.5) is None
    assert guidance.submit(changed, now=1.0) is not None
    assert guidance.submit(
        scene(level='HIGH', zone='LEFT', direction='NO_CLEAR_PATH'),
        now=1.1,
    )['category'] == 'NO_CLEAR_PATH'


def test_audio_disabled_and_invalid_scenes_do_not_enqueue():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker, AudioConfig(enabled=False))

    assert guidance.submit(scene()) is None
    assert guidance.submit(None) is None
    assert guidance.set_enabled(True)['state'] == 'READY'
    assert guidance.submit({'objects': 'invalid'}) is None
    assert speaker.calls == []


def test_zero_volume_is_muted_and_invalid_objects_are_ignored():
    speaker = FakeSpeaker()
    guidance = AudioGuidance(speaker, AudioConfig(volume=0))
    invalid = scene()
    invalid['objects'][0].pop('risk_score')

    assert guidance.status()['state'] == 'MUTED'
    assert guidance.submit(invalid) is None
    assert speaker.calls == []


def test_tts_submission_failure_is_reported_without_propagating():
    guidance = AudioGuidance(FakeSpeaker(fail=True))

    assert guidance.submit(scene()) is None
    assert guidance.status()['state'] == 'ERROR'
    assert 'mock speech failure' in guidance.status()['error']
    assert guidance.submit(scene(), now=1) is None


def test_audio_overlay_displays_state_last_alert_and_priority():
    import numpy as np

    from spatial import SpatialIntelligence
    from viz import draw_overlay

    frame = np.zeros((120, 300, 3), dtype=np.uint8)
    spatial = SpatialIntelligence().analyze(frame.shape, [])
    rendered = draw_overlay(
        frame,
        [],
        spatial=spatial,
        audio_status={
            'state': 'READY',
            'priority': 'HIGH',
            'last_alert': 'Obstacle ahead. Please stop and assess.',
        },
    )

    assert rendered.shape == frame.shape
    assert np.any(rendered[36:82] != frame[36:82])


def test_tts_queue_orders_priority_and_drops_low_priority_on_overflow():
    entered = threading.Event()
    release = threading.Event()
    spoken = []

    def synthesize(text, **_settings):
        if text == 'active':
            entered.set()
            release.wait(timeout=2)
        spoken.append(text)

    worker = TTSWorker(max_queue_size=2, synthesizer=synthesize)
    try:
        assert worker.speak('active', priority=0)
        assert entered.wait(timeout=1)
        assert worker.speak('low', priority=20)
        assert worker.speak('medium', priority=50)
        assert worker.speak('high', priority=90)
        assert worker.status()['queued'] == 2
        assert worker.status()['dropped'] == 1
        release.set()
        deadline = time.time() + 2
        while worker.status()['queued'] and time.time() < deadline:
            time.sleep(0.01)
        while len(spoken) < 3 and time.time() < deadline:
            time.sleep(0.01)
        assert spoken == ['active', 'high', 'medium']
    finally:
        release.set()
        worker.stop()


def test_urgent_submission_clears_stale_queued_speech():
    entered = threading.Event()
    release = threading.Event()
    spoken = []

    def synthesize(text, **_settings):
        if text == 'active':
            entered.set()
            release.wait(timeout=2)
        spoken.append(text)

    worker = TTSWorker(max_queue_size=3, synthesizer=synthesize)
    try:
        assert worker.speak('active')
        assert entered.wait(timeout=1)
        assert worker.speak('stale low', priority=20)
        assert worker.speak('stale medium', priority=50)
        assert worker.speak('urgent', priority=100, clear_queue=True)
        assert worker.status()['queued'] == 1
        release.set()
        deadline = time.time() + 2
        while len(spoken) < 2 and time.time() < deadline:
            time.sleep(0.01)
        assert spoken == ['active', 'urgent']
    finally:
        release.set()
        worker.stop()


def test_worker_shutdown_completes_after_active_synthesis_returns():
    entered = threading.Event()
    release = threading.Event()

    def synthesize(_text, **_settings):
        entered.set()
        release.wait(timeout=2)

    worker = TTSWorker(synthesizer=synthesize)
    assert worker.speak('active')
    assert entered.wait(timeout=1)
    timer = threading.Timer(0.05, release.set)
    timer.start()
    worker.stop()
    timer.join()

    assert not worker.thread.is_alive()
    assert worker.status()['state'] == 'stopped'


def test_worker_shutdown_drops_queued_messages():
    entered = threading.Event()
    release = threading.Event()
    spoken = []

    def synthesize(text, **_settings):
        if text == 'active':
            entered.set()
            release.wait(timeout=2)
        spoken.append(text)

    worker = TTSWorker(synthesizer=synthesize)
    assert worker.speak('active')
    assert entered.wait(timeout=1)
    assert worker.speak('stale queued message')
    timer = threading.Timer(0.05, release.set)
    timer.start()
    worker.stop()
    timer.join()

    assert worker.status()['queued'] == 0
    assert worker.status()['state'] == 'stopped'
    assert spoken == ['active']


class FakePowerShellProcess:
    def __init__(self):
        self.started = threading.Event()
        self.finished = threading.Event()
        self.returncode = None
        self.terminated = False

    def communicate(self, _input=None, timeout=None):
        self.started.set()
        if not self.finished.wait(timeout):
            raise TimeoutError('fake speech process timed out')
        return '', ''

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 1
        self.finished.set()

    def kill(self):
        self.terminate()

    def finish(self):
        self.returncode = 0
        self.finished.set()


def test_shutdown_allows_active_windows_speech_to_finish(monkeypatch):
    process = FakePowerShellProcess()
    monkeypatch.setattr(tts_module, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(
        tts_module.subprocess,
        'Popen',
        lambda *_args, **_kwargs: process,
    )
    worker = TTSWorker()
    assert worker.speak('final alert', priority=50)
    assert process.started.wait(timeout=1)
    timer = threading.Timer(0.05, process.finish)
    timer.start()

    worker.stop(timeout=1)
    timer.join()

    assert not process.terminated
    assert worker.status()['state'] == 'stopped'
    assert worker.status()['last_spoken'] == 'final alert'
    assert worker.status()['error'] is None


def test_shutdown_cancels_stuck_windows_speech_without_backend_error(monkeypatch):
    process = FakePowerShellProcess()
    monkeypatch.setattr(tts_module, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(
        tts_module.subprocess,
        'Popen',
        lambda *_args, **_kwargs: process,
    )
    worker = TTSWorker()
    assert worker.speak('stuck alert', priority=50)
    assert process.started.wait(timeout=1)

    worker.stop(timeout=0.01)

    assert process.terminated
    assert worker.status()['state'] == 'stopped'
    assert worker.status()['error'] is None


def test_tts_failure_is_visible_and_worker_stays_usable():
    calls = []

    def synthesize(text, **_settings):
        calls.append(text)
        if text == 'fail':
            raise RuntimeError('backend unavailable')

    worker = TTSWorker(synthesizer=synthesize)
    try:
        assert worker.speak('fail', priority=50)
        deadline = time.time() + 1
        while worker.status()['error'] is None and time.time() < deadline:
            time.sleep(0.01)
        assert 'backend unavailable' in worker.status()['error']
        assert worker.speak('recover', priority=50)
        deadline = time.time() + 1
        while worker.status()['last_spoken'] != 'recover' and time.time() < deadline:
            time.sleep(0.01)
        assert worker.status()['last_spoken'] == 'recover'
    finally:
        worker.stop()


def test_tts_rejects_invalid_settings_and_drains_queue_on_shutdown():
    worker = TTSWorker(synthesizer=lambda *_args, **_kwargs: None)
    try:
        assert worker.speak('', priority=90) is False
        assert worker.speak('bad volume', volume=101) is False
    finally:
        worker.stop()
