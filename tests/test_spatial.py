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


def test_non_metric_depth_exposes_none_ttc_fields():
    depth = np.full((90, 300), 5.0, dtype=np.float32)
    tracks = [{'id': 1, 'bbox': [120, 35, 180, 80], 'velocity': [0.0, 0.0], 'area_growth': 0.0}]
    eng = engine()
    res1 = eng.analyze((90, 300, 3), [detection([120, 35, 180, 80])], depth, tracks=tracks, depth_is_metric=False, timestamp=1.0)
    res2 = eng.analyze((90, 300, 3), [detection([120, 35, 180, 80])], depth, tracks=tracks, depth_is_metric=False, timestamp=1.5)
    obj = res2['objects'][0]

    assert obj['approach_speed_mps'] is None
    assert obj['ttc_s'] is None
    assert obj['ttc'] is None


def test_metric_approach_speed_and_ttc_calculation():
    eng = engine()
    bbox = [120, 35, 180, 80]
    tracks = [{'id': 7, 'bbox': bbox, 'velocity': [0.0, 0.0], 'area_growth': 0.0}]

    # Approaching at 2.0 m/s: 4.0m -> 3.0m -> 2.0m over 1.0s
    for idx, (ts, dist) in enumerate([(10.0, 4.0), (10.5, 3.0), (11.0, 2.0)], start=1):
        depth = np.full((90, 300), dist, dtype=np.float32)
        res = eng.analyze(
            (90, 300, 3),
            [detection(bbox, class_name='person')],
            depth,
            tracks=tracks,
            depth_version=idx,
            depth_is_metric=True,
            timestamp=ts,
        )

    obj = res['objects'][0]
    assert obj['distance_m'] == pytest.approx(2.0)
    assert obj['approach_speed_mps'] == pytest.approx(2.0, abs=1e-3)
    assert obj['ttc_s'] == pytest.approx(1.0)
    assert obj['ttc'] == pytest.approx(1.0)
    assert obj['approaching'] is True


def test_async_depth_version_deduplication_prevents_zero_speed_artifact():
    eng = engine()
    bbox = [120, 35, 180, 80]
    tracks = [{'id': 3, 'bbox': bbox, 'velocity': [0.0, 0.0], 'area_growth': 0.0}]

    # Version 1 at t=1.0 (4.0m), then reused at t=1.1, t=1.2, t=1.3 with same version=1
    depth_v1 = np.full((90, 300), 4.0, dtype=np.float32)
    for ts in (1.0, 1.1, 1.2, 1.3):
        res_reused = eng.analyze(
            (90, 300, 3),
            [detection(bbox)],
            depth_v1,
            tracks=tracks,
            depth_version=1,
            depth_is_metric=True,
            timestamp=ts,
        )
    # Only 1 unique depth_version sample recorded -> should NOT report 0.0 m/s
    assert len(eng._track_distance_history[3]) == 1
    assert res_reused['objects'][0]['approach_speed_mps'] is None
    assert res_reused['objects'][0]['ttc_s'] is None

    # Version 2 arrives at t=1.5 with 3.0m -> dt=0.5s, speed = 2.0 m/s, ttc = 1.5s
    depth_v2 = np.full((90, 300), 3.0, dtype=np.float32)
    res_v2 = eng.analyze(
        (90, 300, 3),
        [detection(bbox)],
        depth_v2,
        tracks=tracks,
        depth_version=2,
        depth_is_metric=True,
        timestamp=1.5,
    )
    obj = res_v2['objects'][0]
    assert len(eng._track_distance_history[3]) == 2
    assert obj['approach_speed_mps'] == pytest.approx(2.0, abs=1e-3)
    assert obj['ttc_s'] == pytest.approx(1.5)


def test_metric_deadband_receding_and_ttc_cap():
    eng = engine()
    bbox = [120, 35, 180, 80]

    # Deadband: 0.05 m/s (< 0.15) -> 0.0 m/s, not approaching
    trk_slow = [{'id': 10, 'bbox': bbox, 'velocity': [0.0, 5.0], 'area_growth': 0.1}]
    eng.analyze((90, 300, 3), [detection(bbox)], np.full((90, 300), 3.0, dtype=np.float32),
                tracks=trk_slow, depth_version=1, depth_is_metric=True, timestamp=0.0)
    res_slow = eng.analyze((90, 300, 3), [detection(bbox)], np.full((90, 300), 2.95, dtype=np.float32),
                           tracks=trk_slow, depth_version=2, depth_is_metric=True, timestamp=1.0)
    assert res_slow['objects'][0]['approach_speed_mps'] == pytest.approx(0.0)
    assert res_slow['objects'][0]['ttc_s'] is None
    assert res_slow['objects'][0]['approaching'] is False

    # Receding: moving away at 1.0 m/s -> -1.0 m/s, ttc None
    trk_rec = [{'id': 11, 'bbox': bbox, 'velocity': [0.0, 0.0], 'area_growth': 0.0}]
    eng.analyze((90, 300, 3), [detection(bbox)], np.full((90, 300), 2.0, dtype=np.float32),
                tracks=trk_rec, depth_version=1, depth_is_metric=True, timestamp=0.0)
    res_rec = eng.analyze((90, 300, 3), [detection(bbox)], np.full((90, 300), 3.0, dtype=np.float32),
                          tracks=trk_rec, depth_version=2, depth_is_metric=True, timestamp=1.0)
    assert res_rec['objects'][0]['approach_speed_mps'] == pytest.approx(-1.0, abs=1e-3)
    assert res_rec['objects'][0]['ttc_s'] is None
    assert res_rec['objects'][0]['approaching'] is False

    # TTC > 10.0s is capped to None (distance 5.0m at 0.3 m/s -> 16.67s > 10.0s)
    trk_far = [{'id': 12, 'bbox': bbox, 'velocity': [0.0, 0.0], 'area_growth': 0.0}]
    eng.analyze((90, 300, 3), [detection(bbox)], np.full((90, 300), 5.3, dtype=np.float32),
                tracks=trk_far, depth_version=1, depth_is_metric=True, timestamp=0.0)
    res_far = eng.analyze((90, 300, 3), [detection(bbox)], np.full((90, 300), 5.0, dtype=np.float32),
                          tracks=trk_far, depth_version=2, depth_is_metric=True, timestamp=1.0)
    assert res_far['objects'][0]['approach_speed_mps'] == pytest.approx(0.3, abs=1e-3)
    assert res_far['objects'][0]['ttc_s'] is None
    assert res_far['objects'][0]['approaching'] is True


def test_stale_track_history_pruned_after_3s_and_velocity_boost_ttc_scaling():
    eng_no_boost = engine(enable_velocity_boost=False, approach_boost_max=0.20)
    eng_boost = engine(enable_velocity_boost=True, approach_boost_max=0.20)
    bbox = [20, 10, 50, 30]  # low baseline risk so boost doesn't clip at 1.0
    tracks = [{'id': 20, 'bbox': bbox, 'velocity': [0.0, 0.0], 'area_growth': 0.0}]

    # Approach from 4.0m to 2.0m in 1.0s -> speed 2.0 m/s, ttc = 1.0s -> scale = min(1.0, max(0.5, (4.0-1.0)/3.0)) = 1.0
    for eng in (eng_no_boost, eng_boost):
        eng.analyze((90, 300, 3), [detection(bbox, confidence=0.5)], np.full((90, 300), 4.0, dtype=np.float32),
                    tracks=tracks, depth_version=1, depth_is_metric=True, timestamp=1.0)
    res_plain = eng_no_boost.analyze((90, 300, 3), [detection(bbox, confidence=0.5)], np.full((90, 300), 2.0, dtype=np.float32),
                                     tracks=tracks, depth_version=2, depth_is_metric=True, timestamp=2.0)
    res_boost = eng_boost.analyze((90, 300, 3), [detection(bbox, confidence=0.5)], np.full((90, 300), 2.0, dtype=np.float32),
                                  tracks=tracks, depth_version=2, depth_is_metric=True, timestamp=2.0)

    assert res_boost['objects'][0]['ttc_s'] == pytest.approx(1.0)
    assert res_boost['objects'][0]['risk_score'] == pytest.approx(
        res_plain['objects'][0]['risk_score'] + 0.20, abs=1e-4
    )

    # After > 3.0s without updates, track history is pruned
    eng_boost.analyze((90, 300, 3), [], None, depth_is_metric=True, timestamp=6.0)
    assert 20 not in eng_boost._track_distance_history


def test_viz_overlay_renders_ttc_label_without_error():
    frame = np.zeros((120, 320, 3), dtype=np.uint8)
    eng = engine()
    bbox = [120, 35, 180, 80]
    tracks = [{'id': 5, 'bbox': bbox, 'velocity': [0.0, 0.0], 'area_growth': 0.0}]
    eng.analyze(frame.shape, [detection(bbox, class_name='person')], np.full((120, 320), 4.0, dtype=np.float32),
                tracks=tracks, depth_version=1, depth_is_metric=True, timestamp=1.0)
    scene = eng.analyze(frame.shape, [detection(bbox, class_name='person')], np.full((120, 320), 2.0, dtype=np.float32),
                        tracks=tracks, depth_version=2, depth_is_metric=True, timestamp=2.0)
    assert scene['objects'][0]['ttc_s'] == pytest.approx(1.0)

    rendered = draw_overlay(frame, scene['objects'], spatial=scene)
    assert rendered.shape == frame.shape
    assert np.any(rendered != frame)
