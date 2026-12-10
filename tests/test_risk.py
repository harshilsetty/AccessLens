from src.risk import compute_risk, compute_ttc


def test_higher_relative_inverse_depth_increases_risk():
    bbox = [40, 40, 60, 55]

    farther_score = compute_risk(bbox, 0.1, (100, 100, 3))
    closer_score = compute_risk(bbox, 0.9, (100, 100, 3))

    assert closer_score > farther_score


def test_relative_depth_does_not_produce_metric_ttc():
    assert compute_ttc(0.9, 3.0) is None
