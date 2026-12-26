from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dashboard_runtime import DashboardRuntime
import detection
from model_cache import ModelCache
from spatial import SpatialConfig, SpatialIntelligence
from tracker import TrackerManager
from viz import draw_overlay


def test_model_cache_hits_and_live_updates():
    created = []

    class DummyDetector:
        def __init__(self, weights, imgsz, conf, **_kwargs):
            self.weights = weights
            self.imgsz = imgsz
            self.conf = conf
            self.classes = None
            created.append(self)

        def set_conf(self, conf):
            self.conf = conf

        def set_allowed_classes(self, classes):
            self.classes = classes

    class DummyDepth:
        def __init__(self, device=None):
            self.device = device

    cache = ModelCache(detector_factory=DummyDetector, depth_factory=DummyDepth)
    d1 = cache.get_detector('yolov8n.pt', 320, conf=0.2, allowed_classes=['person'])
    d2 = cache.get_detector('yolov8n.pt', 320, conf=0.5, allowed_classes=['chair'])
    assert d1 is d2
    assert len(created) == 1
    assert d2.conf == 0.5
    assert d2.classes == ['chair']

    m1 = cache.get_depth_estimator()
    m2 = cache.get_depth_estimator()
    assert m1 is m2
    stats = cache.stats()
    assert stats['hits'] == 2
    assert stats['misses'] == 2
    cache.clear()
    assert cache.stats()['detectors_cached'] == 0


def test_detector_vectorized_boxes_and_class_filtering(monkeypatch):
    class FakeVectorBoxes:
        def __init__(self):
            self.xyxy = torch.tensor([[1.0, 2.0, 20.0, 30.0], [5.0, 6.0, 40.0, 50.0]])
            self.conf = torch.tensor([0.9, 0.85])
            self.cls = torch.tensor([0, 56])

        def __len__(self):
            return 2

    class FakeYOLO:
        names = {0: 'person', 56: 'chair'}

        def __init__(self, _w):
            pass

        def __call__(self, _frame, **_kwargs):
            return [SimpleNamespace(boxes=FakeVectorBoxes())]

    monkeypatch.setattr(detection, 'YOLO', FakeYOLO)
    monkeypatch.setattr(detection.torch.cuda, 'is_available', lambda: False)
    det = detection.YoloDetector('test.pt', conf=0.25, allowed_classes=['person'])
    res = det.detect(np.zeros((64, 64, 3), dtype=np.uint8))
    assert len(res) == 1
    assert res[0][5] == 0

    det.set_allowed_classes(None)
    assert len(det.detect(np.zeros((64, 64, 3), dtype=np.uint8))) == 2


def test_tracker_isolated_ids_and_spatial_velocity_semantic_boost():
    t1 = TrackerManager()
    t2 = TrackerManager()
    t1.update([[10, 10, 50, 50, 0.9, 0]], frame_idx=1)
    tracks1 = t1.update([[10, 10, 50, 50, 0.9, 0]], frame_idx=2)
    t2.update([[10, 10, 50, 50, 0.9, 0]], frame_idx=1)
    tracks2 = t2.update([[8, 12, 54, 58, 0.9, 0]], frame_idx=2)
    assert tracks1[0]['id'] == 0
    assert tracks2[0]['id'] == 0
    assert tracks2[0]['area_growth'] > 0

    base_engine = SpatialIntelligence(SpatialConfig(enable_velocity_boost=False, enable_semantic_weights=False))
    boosted_engine = SpatialIntelligence(SpatialConfig(enable_velocity_boost=True, enable_semantic_weights=True))
    depth = np.full((100, 300), 5.0, dtype=np.float32)
    dets = [{'bbox': [8, 12, 54, 58], 'confidence': 0.85, 'class_id': 0, 'class_name': 'person'}]

    base_res = base_engine.analyze((100, 300, 3), dets, depth, tracks=tracks2, depth_version=1)
    boosted_res = boosted_engine.analyze((100, 300, 3), dets, depth, tracks=tracks2, depth_version=1)
    assert boosted_res['objects'][0]['approaching'] is True
    assert boosted_res['objects'][0]['risk_score'] > base_res['objects'][0]['risk_score']


def test_viz_overlay_modes():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    depth = np.tile(np.linspace(1.0, 10.0, 200, dtype=np.float32), (100, 1))
    scene = SpatialIntelligence().analyze(
        frame.shape,
        [{'bbox': [60, 20, 130, 80], 'confidence': 0.9, 'class_id': 0, 'class_name': 'person'}],
        depth,
    )
    depth_vis = draw_overlay(frame, scene['objects'], spatial=scene, overlay_mode='depth', depth_map=depth)
    split_vis = draw_overlay(frame, scene['objects'], spatial=scene, overlay_mode='split', depth_map=depth, fps=50.0)
    min_vis = draw_overlay(frame, scene['objects'], spatial=scene, overlay_mode='minimal', fps=50.0)
    assert depth_vis.shape == (100, 200, 3)
    assert split_vis.shape == (100, 400, 3)
    assert min_vis.shape == (100, 200, 3)


def test_dashboard_runtime_live_controls_and_stream_reconnect(tmp_path):
    class FlakyStreamCapture:
        attempts = 0

        def __init__(self, _src):
            FlakyStreamCapture.attempts += 1
            self.call_num = FlakyStreamCapture.attempts
            self.reads = 0

        def isOpened(self):
            return True

        def read(self):
            self.reads += 1
            if self.call_num == 1 and self.reads == 1:
                return True, np.zeros((90, 300, 3), dtype=np.uint8)
            if self.call_num == 1:
                return False, None  # Trigger reconnect on attempt 2
            if self.call_num == 2 and self.reads == 1:
                return True, np.zeros((90, 300, 3), dtype=np.uint8)
            return False, None

        def release(self):
            pass

    class StubDetector:
        device = 'cpu'
        model = SimpleNamespace(names={0: 'chair'})

        def __init__(self, **_kw):
            self.conf = 0.2
            self.classes = None

        def set_conf(self, conf):
            self.conf = conf

        def set_allowed_classes(self, classes):
            self.classes = classes

        def detect(self, _frame):
            return [[100, 20, 200, 85, 0.9, 0]]

    class StubDepth:
        device = 'cpu'

        def estimate(self, frame, _boxes):
            return np.ones(frame.shape[:2], dtype=np.float32)

    class StubSpeaker:
        def speak(self, *_a, **_kw):
            return True

        def status(self):
            return {'state': 'ready', 'last_spoken': None, 'last_spoken_priority': None, 'queued': 0, 'error': None}

        def stop(self):
            pass

    runtime = DashboardRuntime(
        source='http://example.invalid/live.mjpg',
        detector_factory=StubDetector,
        depth_factory=StubDepth,
        speaker_factory=StubSpeaker,
        capture_factory=FlakyStreamCapture,
        reconnect_attempts=1,
        reconnect_delay_s=0.01,
        recording_dir=str(tmp_path / 'sessions'),
    )
    assert runtime.set_overlay_mode('split') == 'split'
    assert runtime.handle_api_control({'action': 'set_conf', 'conf': 0.55})['conf'] == 0.55
    runtime.start()
    runtime._thread.join(timeout=5)
    assert not runtime._thread.is_alive()

    snap = runtime.snapshot()
    assert snap['telemetry']['reconnects'] >= 1
    assert snap['frame_count'] == 2


def test_src_utils_import_not_shadowed_by_foreign_utils(tmp_path, monkeypatch):
    import importlib

    foreign_dir = tmp_path / 'foreign_midas'
    foreign_dir.mkdir()
    (foreign_dir / 'utils.py').write_text('def unrelated():\n    return 1\n', encoding='utf-8')

    monkeypatch.syspath_prepend(str(foreign_dir))
    monkeypatch.delitem(sys.modules, 'utils', raising=False)
    import src.spatial as pkg_spatial
    reloaded = importlib.reload(pkg_spatial)
    assert callable(reloaded.iou)

    import spatial as top_spatial
    reloaded_top = importlib.reload(top_spatial)
    assert callable(reloaded_top.iou)


def test_metric_depth_spatial_and_audio_distance_reporting():
    from audio_guidance import AudioGuidance
    from depth import colorize_depth

    depth_m = np.full((100, 300), 4.5, dtype=np.float32)
    depth_m[30:90, 110:190] = 1.25  # 1.25 metres away in centre corridor
    scene = SpatialIntelligence().analyze(
        (100, 300, 3),
        [{'bbox': [110, 30, 190, 90], 'confidence': 0.95, 'class_id': 2, 'class_name': 'chair'}],
        depth_m,
        depth_is_metric=True,
    )
    assert scene['depth_convention'] == 'metric_depth_meters_smaller_is_closer'
    obj = scene['objects'][0]
    assert obj['distance_m'] == 1.25
    assert obj['relative_proximity'] == 'NEARER_IN_FRAME'
    assert obj['risk_level'] == 'HIGH'

    colored = colorize_depth(depth_m, is_metric=True)
    assert colored.shape == (100, 300, 3)

    spoken = []

    class DummySpeaker:
        def speak(self, text, **_kw):
            spoken.append(text)
            return True

        def status(self):
            return {'state': 'ready', 'last_spoken': spoken[-1] if spoken else None, 'queued': 0, 'error': None}

    alert = AudioGuidance(DummySpeaker()).submit(scene)
    assert alert is not None
    assert '1.2 metres away' in alert['message'] or '1.3 metres away' in alert['message']


def test_bytetrack_two_stage_recovers_low_conf_occlusion_and_ignores_noise():
    tracker = TrackerManager(high_conf_thresh=0.45, low_conf_thresh=0.15)
    # Confirm track on frames 1-2 with high confidence
    tracker.update([[50, 50, 120, 150, 0.90, 0]], frame_idx=1)
    t2 = tracker.update([[52, 50, 122, 150, 0.88, 0]], frame_idx=2)
    assert len(t2) == 1 and t2[0]['id'] == 0

    # Frame 3: target drops to low confidence (partial occlusion) + unrelated low-conf noise far away
    t3 = tracker.update([
        [54, 51, 124, 151, 0.22, 0],
        [400, 300, 450, 360, 0.20, 2],
    ], frame_idx=3)
    assert len(t3) == 1
    assert t3[0]['id'] == 0  # Recovered via stage-2 ByteTrack; noise did NOT spawn a new track


def test_walkable_segmenter_floor_and_dropoff_detection():
    from segmentation import WalkableSurfaceSegmenter

    seg = WalkableSurfaceSegmenter()
    frame = np.full((120, 240, 3), (110, 120, 115), dtype=np.uint8)
    # Smooth floor depth ramp (1.0m at bottom to 3.5m at top)
    smooth_depth = np.tile(np.linspace(3.5, 1.0, 120, dtype=np.float32)[:, None], (1, 240))
    res_smooth = seg.segment(frame, smooth_depth, detections=[], depth_is_metric=True)
    assert res_smooth['overall_coverage'] > 0.5
    assert res_smooth['dropoff_warning'] is False

    # Abrupt 1.5m step drop-off in lower centre walking corridor
    cliff_depth = smooth_depth.copy()
    cliff_depth[95:, 60:180] = 3.2
    res_cliff = seg.segment(frame, cliff_depth, detections=[], depth_is_metric=True)
    assert res_cliff['dropoff_warning'] is True


def test_binaural_stereo_panning_left_and_right():
    import io
    import wave
    from spatial_audio import BinauralCueEngine, synthesize_binaural_wav

    def rms_lr(wav_bytes):
        with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
            assert wf.getnchannels() == 2
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype='<i2').reshape(-1, 2).astype(np.float32)
        return float(np.sqrt(np.mean(samples[:, 0] ** 2))), float(np.sqrt(np.mean(samples[:, 1] ** 2)))

    l_rms_left, r_rms_left = rms_lr(synthesize_binaural_wav(zone='LEFT', priority='HIGH'))
    l_rms_right, r_rms_right = rms_lr(synthesize_binaural_wav(zone='RIGHT', priority='HIGH'))
    assert l_rms_left > r_rms_left * 3.0
    assert r_rms_right > l_rms_right * 3.0

    played = []
    engine = BinauralCueEngine(enabled=True, player=lambda data, **kw: played.append((len(data), kw)))
    assert engine.play_cue(zone='LEFT', priority='HIGH', volume=80) is True
    assert len(played) == 1 and played[0][1]['zone'] == 'LEFT'


def test_natural_voice_mode_is_human_concise_and_non_repetitive():
    from audio_guidance import AudioConfig, AudioGuidance

    spoken = []

    class DummySpeaker:
        def speak(self, text, **_kw):
            spoken.append(text)
            return True

        def status(self):
            return {'state': 'ready', 'last_spoken': spoken[-1] if spoken else None, 'queued': 0, 'error': None}

    guidance = AudioGuidance(DummySpeaker(), AudioConfig(style='natural'))

    # 1. LOW-risk background objects stay silent (no clutter)
    low_scene = {
        'preferred_direction': 'CENTRE',
        'corridor_scores': {'LEFT': 0.9, 'CENTRE': 0.95, 'RIGHT': 0.85},
        'objects': [{'class_name': 'lamp', 'zone': 'RIGHT', 'risk_level': 'LOW', 'risk_score': 0.2, 'confidence': 0.9}],
    }
    assert guidance.submit(low_scene, now=0.0) is None

    # 2. HIGH-risk named obstacle with clear side gives concise human instruction
    high_scene = {
        'preferred_direction': 'LEFT',
        'corridor_scores': {'LEFT': 0.92, 'CENTRE': 0.25, 'RIGHT': 0.40},
        'objects': [{
            'class_name': 'chair', 'zone': 'CENTRE', 'risk_level': 'HIGH',
            'risk_score': 0.85, 'confidence': 0.95, 'distance_m': 1.2,
        }],
    }
    a1 = guidance.submit(high_scene, now=1.0)
    assert a1 is not None
    assert a1['message'] == 'Chair close ahead, 1.2 metres, step left.'

    # 3. Same static scene stays quiet for 12s (no nagging every 1.5s)
    assert guidance.submit(high_scene, now=5.0) is None
    assert guidance.submit(high_scene, now=10.0) is None

    # 4. Path clears -> announces "All clear ahead." once, then stays silent
    clear_scene = {
        'preferred_direction': 'CENTRE',
        'corridor_scores': {'LEFT': 0.95, 'CENTRE': 0.98, 'RIGHT': 0.95},
        'objects': [],
    }
    a_clear = guidance.submit(clear_scene, now=14.0)
    assert a_clear is not None and a_clear['message'] == 'All clear ahead.'
    assert guidance.submit(clear_scene, now=20.0) is None

    # 5. Drop-off hazard immediately speaks human warning
    dropoff_scene = {**clear_scene, 'dropoff_warning': True}
    a_drop = guidance.submit(dropoff_scene, now=21.0)
    assert a_drop is not None and 'drop-off ahead' in a_drop['message'].lower()


def test_dashboard_runtime_scene_reader_controls_raw_frame_and_ttc(tmp_path):
    import pytest

    # 1. Verify _match_tracks preserves metric ttc_s on spatial_obj['ttc']
    matched = DashboardRuntime._match_tracks(
        {
            'objects': [
                {
                    'bbox': [10, 10, 60, 80],
                    'detection_index': 0,
                    'risk_score': 0.8,
                    'class_id': 0,
                    'ttc_s': 1.75,
                }
            ]
        },
        [{'id': 7, 'bbox': [10, 10, 60, 80]}],
    )
    assert matched[0]['track_id'] == 7
    assert matched[0]['ttc'] == 1.75

    # 2. Verify on-demand controls, _raw_frame isolation, and audio_cooldowns
    raw_pixel_value = 37
    raw_frame = np.full((90, 240, 3), raw_pixel_value, dtype=np.uint8)
    spoken_log = []
    ocr_received_frames = []

    class OneFrameCapture:
        def __init__(self, _src):
            self.sent = False

        def isOpened(self):
            return True

        def read(self):
            if not self.sent:
                self.sent = True
                return True, raw_frame.copy()
            return False, None

        def release(self):
            pass

    class StubDetector:
        device = 'cpu'
        model = SimpleNamespace(names={0: 'chair'})

        def __init__(self, **_kw):
            pass

        def detect(self, _frame):
            return [[80, 20, 160, 85, 0.92, 0]]

    class StubDepth:
        device = 'cpu'
        is_metric = True

        def estimate(self, frame, _boxes):
            return np.full(frame.shape[:2], 1.4, dtype=np.float32)

    class RecordingSpeaker:
        def speak(self, text, **kw):
            spoken_log.append((text, kw))
            return True

        def status(self):
            return {
                'state': 'ready',
                'last_spoken': spoken_log[-1][0] if spoken_log else None,
                'last_spoken_priority': None,
                'queued': 0,
                'error': None,
            }

        def stop(self):
            pass

    class StubSignReader:
        def read_text(self, frame):
            ocr_received_frames.append(frame.copy())
            return {'ok': True, 'texts': ['EXIT'], 'summary': 'Sign reads: EXIT.'}

    runtime = DashboardRuntime(
        source='fake_clip.mp4',
        detector_factory=StubDetector,
        depth_factory=StubDepth,
        speaker_factory=RecordingSpeaker,
        capture_factory=OneFrameCapture,
        audio_cooldowns={'high_cooldown': 3.25},
        recording_dir=str(tmp_path / 'sessions'),
    )
    runtime._sign_reader = StubSignReader()

    # Before any frame: read_text returns graceful unavailable message; repeat_last falls back
    pre_read = runtime.handle_api_control({'action': 'read_text'})
    assert pre_read['ok'] is False
    assert 'No camera frame available yet.' in pre_read['summary']

    pre_repeat = runtime.handle_api_control({'action': 'repeat_last'})
    assert pre_repeat['ok'] is True
    assert pre_repeat['message'] == 'No recent alert to repeat.'

    with pytest.raises(ValueError):
        runtime.handle_api_control({'action': 'find_object', 'query': '   '})

    runtime.start()
    runtime._thread.join(timeout=5)
    assert not runtime._thread.is_alive()

    # Audio cooldowns applied from __init__ and hot-updatable via set_audio_controls
    assert runtime._audio_guidance is not None
    assert runtime._audio_guidance.config.high_cooldown == 3.25
    runtime.set_audio_controls(cooldowns={'high_cooldown': 1.75})
    assert runtime._audio_guidance.config.high_cooldown == 1.75

    # _raw_frame must hold clean pre-overlay pixels, distinct from annotated _frame
    assert runtime._raw_frame is not None
    assert runtime._frame is not None
    assert np.array_equal(runtime._raw_frame, raw_frame)
    assert not np.array_equal(runtime._frame, raw_frame)

    # describe_scene, find_object, repeat_last, read_text via handle_api_control
    desc_res = runtime.handle_api_control({'action': 'describe_scene'})
    assert desc_res['ok'] is True
    assert 'chair' in desc_res['message'].lower()

    find_res = runtime.handle_api_control({'action': 'find_object', 'query': 'chair'})
    assert find_res['ok'] is True
    assert 'chair' in find_res['message'].lower()

    repeat_res = runtime.handle_api_control({'action': 'repeat_last'})
    assert repeat_res['ok'] is True
    assert repeat_res['message'] != 'No recent alert to repeat.'

    read_res = runtime.handle_api_control({'action': 'read_text'})
    assert read_res['ok'] is True
    assert read_res['texts'] == ['EXIT']
    assert len(ocr_received_frames) == 1
    assert np.array_equal(ocr_received_frames[0], raw_frame)

    # Mobile control forwarding for new voice actions
    before_spoken = len(spoken_log)
    runtime._handle_mobile_control({'action': 'find_object', 'query': 'chair'})
    assert len(spoken_log) == before_spoken + 1
    assert 'chair' in spoken_log[-1][0].lower()


def test_dashboard_runtime_mobile_camera_source_integration(tmp_path):
    import cv2
    import time

    class StubDetector:
        device = 'cpu'
        model = SimpleNamespace(names={0: 'chair'})

        def __init__(self, **_kw):
            pass

        def detect(self, _frame):
            return [[80, 20, 160, 85, 0.90, 0]]

    class StubDepth:
        device = 'cpu'

        def estimate(self, frame, _boxes):
            return np.full(frame.shape[:2], 2.0, dtype=np.float32)

    class StubSpeaker:
        def speak(self, *_a, **_kw):
            return True

        def status(self):
            return {'state': 'ready', 'last_spoken': None, 'last_spoken_priority': None, 'queued': 0, 'error': None}

        def stop(self):
            pass

    runtime = DashboardRuntime(
        source='mobile://camera',
        mobile_enabled=False,
        mobile_host='127.0.0.1',
        mobile_port=0,
        detector_factory=StubDetector,
        depth_factory=StubDepth,
        speaker_factory=StubSpeaker,
        recording_dir=str(tmp_path / 'sessions'),
    )
    assert runtime._is_live_stream_source() is True
    runtime.start()
    try:
        # Wait for runtime to reach running state with MobileServer auto-enabled
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = runtime.snapshot(include_frame=False)
            if snap['state'] == 'running' and runtime._mobile_server is not None:
                break
            time.sleep(0.05)

        assert runtime.mobile_enabled is True
        assert runtime._mobile_server is not None
        assert runtime.snapshot(include_frame=False)['state'] == 'running'

        # Push one JPEG frame directly into MobileServer's frame store
        frame = np.full((90, 160, 3), 88, dtype=np.uint8)
        ok, buf = cv2.imencode('.jpg', frame)
        assert ok
        runtime._mobile_server._ingest_jpeg_bytes(buf.tobytes())

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if runtime.snapshot(include_frame=False)['frame_count'] >= 1:
                break
            time.sleep(0.05)

        snap = runtime.snapshot(include_frame=False)
        assert snap['frame_count'] >= 1
    finally:
        assert runtime.stop(timeout=5.0)





