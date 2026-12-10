import numpy as np

from src.path_finder import PathFinder


def test_relative_depth_wall_check_does_not_return_metric_distance():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    relative_depth = np.linspace(0.1, 1.0, 10000, dtype=np.float32).reshape(100, 100)

    _, distance = PathFinder().detect_wall_ahead(frame, relative_depth)

    assert distance is None
