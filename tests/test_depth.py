 
import numpy as np
import pytest
import torch

from src.depth import DepthEstimator


class FakeTransform:
    def __call__(self, image):
        return torch.zeros((1, 3, 2, 3), dtype=torch.float32)


class FakeMiDaS:
    def __call__(self, model_input):
        assert model_input.shape == (1, 3, 2, 3)
        return torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]])


def make_estimator():
    estimator = object.__new__(DepthEstimator)
    estimator.device = torch.device('cpu')
    estimator.transforms = FakeTransform()
    estimator.midas = FakeMiDaS()
    return estimator


def test_depth_output_has_input_dimensions_and_is_finite():
    frame = np.zeros((4, 6, 3), dtype=np.uint8)

    result = make_estimator().estimate(frame, [])

    assert result.shape == (4, 6)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()


def test_bbox_depth_returns_relative_median():
    frame = np.zeros((4, 6, 3), dtype=np.uint8)

    result = make_estimator().estimate(frame, [[0, 0, 6, 4]])

    assert len(result) == 1
    assert 0.1 < result[0] < 0.6


def test_bbox_outside_frame_is_rejected():
    frame = np.zeros((4, 6, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match='does not overlap'):
        make_estimator().estimate(frame, [[10, 10, 12, 12]])
