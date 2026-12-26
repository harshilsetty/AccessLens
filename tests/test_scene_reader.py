import builtins
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from scene_reader import SignTextReader, describe_scene, find_object_in_scene
from spatial import NO_CLEAR_PATH


def _sample_scene(objects=None, preferred='LEFT', scores=None, dropoff=False):
    return {
        'objects': objects if objects is not None else [],
        'preferred_direction': preferred,
        'corridor_scores': scores if scores is not None else {'LEFT': 0.85, 'CENTRE': 0.30, 'RIGHT': 0.60},
        'dropoff_warning': dropoff,
    }


def test_describe_scene_handles_none_and_empty():
    assert 'no scene' in describe_scene(None).lower()
    assert 'no scene' in describe_scene({}).lower()


def test_describe_scene_lists_top_high_medium_obstacles_and_clearest_path():
    scene = _sample_scene(
        objects=[
            {'class_name': 'chair', 'zone': 'RIGHT', 'distance_m': 2.4, 'risk_level': 'MEDIUM', 'risk_score': 0.55},
            {'class_name': 'person', 'zone': 'CENTRE', 'distance_m': 1.3, 'risk_level': 'HIGH', 'risk_score': 0.88},
            {'class_name': 'potted plant', 'zone': 'LEFT', 'distance_m': 4.5, 'risk_level': 'LOW', 'risk_score': 0.15},
            {'class_name': 'table', 'zone': 'LEFT', 'distance_m': 2.0, 'risk_level': 'MEDIUM', 'risk_score': 0.60},
        ],
        preferred='LEFT',
        scores={'LEFT': 0.82, 'CENTRE': 0.25, 'RIGHT': 0.50},
    )

    text = describe_scene(scene, max_objects=2)
    assert 'person ahead at 1.3 meters' in text
    assert 'table on your left at 2.0 meters' in text
    assert 'chair' not in text
    assert 'potted plant' not in text
    assert 'left' in text.lower()
    assert 'clearest path is to your left' in text.lower()


def test_describe_scene_omits_clearest_direction_below_threshold():
    scene = _sample_scene(
        objects=[],
        preferred='CENTRE',
        scores={'LEFT': 0.40, 'CENTRE': 0.50, 'RIGHT': 0.45},
    )
    text = describe_scene(scene)
    assert 'no close obstacles' in text.lower()
    assert 'clearest path' not in text.lower()


def test_describe_scene_handles_dropoff_and_no_clear_path():
    scene = _sample_scene(
        objects=[
            {'class_name': 'bicycle', 'zone': 'CENTRE', 'distance_m': 1.1, 'risk_level': 'HIGH', 'risk_score': 0.92},
        ],
        preferred=NO_CLEAR_PATH,
        scores={'LEFT': 0.10, 'CENTRE': 0.05, 'RIGHT': 0.15},
        dropoff=True,
    )
    text = describe_scene(scene)
    assert 'drop-off' in text.lower()
    assert 'bicycle ahead at 1.1 meters' in text
    assert 'no clear path' in text.lower()


def test_find_object_in_scene_returns_closest_match_case_insensitive():
    scene = _sample_scene(
        objects=[
            {'class_name': 'armchair', 'zone': 'RIGHT', 'distance_m': 3.5, 'risk_score': 0.4},
            {'class_name': 'Chair', 'zone': 'LEFT', 'distance_m': 1.4, 'risk_score': 0.7},
            {'class_name': 'door', 'zone': 'CENTRE', 'distance_m': 2.2, 'risk_score': 0.5},
        ]
    )

    found = find_object_in_scene(scene, 'CHAIR')
    assert 'chair' in found.lower()
    assert 'on your left' in found.lower()
    assert '1.4 meters' in found

    word_match = find_object_in_scene(scene, 'where is the door')
    assert 'door' in word_match.lower()
    assert 'ahead' in word_match.lower()
    assert '2.2 meters' in word_match


def test_find_object_in_scene_not_found_and_empty_inputs():
    assert 'specify' in find_object_in_scene({}, '   ').lower()
    assert 'no laptop found' in find_object_in_scene(None, 'laptop').lower()
    assert 'no laptop found' in find_object_in_scene(_sample_scene([]), 'laptop').lower()


def test_sign_text_reader_mock_engine_filters_and_resizes():
    seen_shapes = []

    class FakeOCR:
        def __call__(self, img):
            seen_shapes.append(img.shape)
            return (
                [
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], 'EXIT', 0.92),
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], 'A', 0.99),       # < 2 alnum chars
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], '!!!', 0.95),     # < 2 alnum chars
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], 'LOWCONF', 0.45), # conf < 0.60
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], 'Restroom', 0.78),
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], 'exit', 0.85),    # duplicate
                ],
                [0.01],
            )

    reader = SignTextReader(ocr_engine=FakeOCR())
    wide_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    result = reader.read_text(wide_frame)

    assert seen_shapes == [(540, 960, 3)]
    assert result['ok'] is True
    assert result['texts'] == ['EXIT', 'Restroom']
    assert 'EXIT' in result['summary']
    assert 'Restroom' in result['summary']


def test_sign_text_reader_empty_result_and_invalid_frame():
    class EmptyOCR:
        def __call__(self, img):
            return (None, None)

    reader = SignTextReader(ocr_engine=EmptyOCR())
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    res = reader.read_text(frame)
    assert res['ok'] is True
    assert res['texts'] == []
    assert 'no readable text' in res['summary'].lower()

    bad = reader.read_text(None)
    assert bad['ok'] is False
    assert bad['texts'] == []


def test_sign_text_reader_graceful_fallback_when_ocr_unavailable(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'rapidocr_onnxruntime':
            raise ImportError('No module named rapidocr_onnxruntime')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)

    reader = SignTextReader()
    # Instantiation must not have attempted import yet
    assert reader._load_attempted is False

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    res = reader.read_text(frame)
    assert reader._load_attempted is True
    assert res['ok'] is False
    assert res['texts'] == []
    assert 'unavailable' in res['summary'].lower()
