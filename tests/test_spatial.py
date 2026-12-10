import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spatial import NO_CLEAR_PATH, SpatialConfig, SpatialIntelligence
from viz import draw_overlay


def engine(**config):
    return SpatialIntelligence(SpatialConfig(**config))


def detection(bbox, confidence=0.9, class_id=0, class_name='object'):
    return {
        'bbox': bbox,
        'confidence': confidence,
        'class_id': class_id,
        'class_name': class_name,
    }


def test_zone_assignment_and_exact_boundaries():
    result = engine().analyze(
        (90, 300, 3),
        [
            detection([20, 10, 40, 30]),
            detection([90, 10, 110, 30]),
            detection([260, 10, 280, 30]),
        ],
    )

    left, boundary, right = result['objects']
    assert left['zone'] == 'LEFT'
    assert boundary['center_zone'] == 'CENTRE'
    assert boundary['zone'] == 'CENTRE'
    assert right['zone'] == 'RIGHT'


def test_box_spanning_zones_reports_overlap_and_center_zone():
    result = engine().analyze(
        (90, 300, 3),
        [detection([90, 10, 220, 30])],
    )
    obj = result['objects'][0]

    assert obj['center_zone'] == 'CENTRE'
    assert obj['zone'] == 'CENTRE'
    assert obj['zones'] == ['CENTRE', 'RIGHT']
    assert obj['zone_shares']['CENTRE'] > obj['zone_shares']['RIGHT']


def test_relative_inverse_depth_is_compared_within_the_frame():
    depth = np.tile(np.arange(1, 301, dtype=np.float32), (90, 1))
    result = engine().analyze(
        (90, 300, 3),
        [
            detection([10, 20, 30, 50]),
            detection([270, 20, 290, 50]),
        ],
        depth,
    )

    far, near = result['objects']
    assert result['depth_convention'] == 'relative_inverse_depth_higher_is_closer'
    assert far['relative_depth'] < near['relative_depth']
    assert far['relative_proximity_score'] < near['relative_proximity_score']
    assert far['relative_proximity'] == 'FARTHER_IN_FRAME'
    assert near['relative_proximity'] == 'NEARER_IN_FRAME'
    assert 'metres' not in result['direction_explanation']


def test_uniform_depth_has_neutral_midrank_proximity():
    depth = np.full((90, 300), 5, dtype=np.float32)
    result = engine().analyze(
        (90, 300, 3),
        [detection([20, 20, 40, 50])],
        depth,
    )

    assert result['objects'][0]['relative_proximity_score'] == pytest.approx(0.5)


def test_risk_classification_accounts_for_position_size_confidence_and_depth():
    depth = np.ones((90, 300), dtype=np.float32)
    depth[:, 100:200] = 10
    result = engine().analyze(
        (90, 300, 3),
        [
            detection([10, 4, 20, 14], confidence=0.25),
            detection([115, 42, 185, 88], confidence=0.99),
        ],
        depth,
    )

    low, high = result['objects']
    assert low['risk_level'] == 'LOW'
    assert high['risk_level'] == 'HIGH'
    assert high['risk_score'] > low['risk_score']


def test_corridor_score_accounts_for_obstacle_overlap():
    result = engine().analyze(
        (90, 300, 3),
        [detection([125, 40, 175, 85])],
    )

    assert result['corridor_scores']['CENTRE'] < result['corridor_scores']['LEFT']
    assert result['preferred_direction'] == 'LEFT'


def test_all_obstructed_corridors_return_no_clear_path():
    depth = np.full((90, 300), 10, dtype=np.float32)
    result = engine().analyze(
        (90, 300, 3),
        [
            detection([0, 35, 100, 89]),
            detection([100, 35, 200, 89]),
            detection([200, 35, 300, 89]),
        ],
        depth,
    )

    assert result['preferred_direction'] == NO_CLEAR_PATH
    assert 'All candidate corridors' in result['direction_explanation']


@pytest.mark.parametrize(
    ('depth', 'expected_status'),
    [
        (None, 'missing'),
        (np.zeros((90, 300), dtype=np.float32), 'invalid'),
        (np.ones((10, 10), dtype=np.float32), 'invalid'),
        (np.full((90, 300), np.nan, dtype=np.float32), 'invalid'),
    ],
)
def test_missing_or_invalid_depth_never_fabricates_proximity(depth, expected_status):
    result = engine().analyze(
        (90, 300, 3),
        [detection([120, 35, 180, 85])],
        depth,
    )
    obj = result['objects'][0]

    assert result['depth_status'] == expected_status
    assert obj['relative_depth'] is None
    assert obj['relative_proximity_score'] is None
    assert obj['relative_proximity'] is None


def test_non_array_numeric_depth_input_is_normalized_before_slicing():
    result = engine().analyze(
        (4, 6, 3),
        [detection([1, 1, 4, 3])],
        [[1, 2, 3, 4, 5, 6]] * 4,
    )

    assert result['depth_status'] == 'valid'
    assert result['objects'][0]['relative_depth'] == pytest.approx(3.0)


def test_empty_detections_do_not_claim_verified_traversability():
    result = engine().analyze((90, 300, 3), [])

    assert result['preferred_direction'] == 'CENTRE'
    assert 'does not verify' in result['direction_explanation']


def test_visual_overlay_renders_spatial_scene():
    frame = np.zeros((90, 300, 3), dtype=np.uint8)
    scene = engine().analyze(
        frame.shape,
        [detection([120, 35, 180, 80])],
    )

    rendered = draw_overlay(frame, scene['objects'], spatial=scene)

    assert rendered.shape == frame.shape
    assert rendered.dtype == frame.dtype
    assert np.any(rendered != frame)


def test_invalid_risk_thresholds_are_rejected():
    with pytest.raises(ValueError):
        SpatialConfig(low_risk_max=0.7, medium_risk_max=0.6)
