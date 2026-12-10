import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from main import find_passable_gaps


def test_relative_depth_is_not_used_for_metric_gap_guidance():
    objects = [
        {'bbox': [100, 100, 200, 300], 'relative_depth': 0.9},
        {'bbox': [400, 100, 500, 300], 'relative_depth': 0.8},
    ]

    assert find_passable_gaps(objects, frame_width=640) == []
