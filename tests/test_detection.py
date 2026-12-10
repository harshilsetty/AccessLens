 
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import detection


class FakeBox:
    def __init__(self, xyxy, confidence, class_id):
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([confidence], dtype=torch.float32)
        self.cls = torch.tensor([class_id], dtype=torch.float32)


def test_detector_extracts_single_element_tensors(monkeypatch):
    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

        def __call__(self, frame, **kwargs):
            self.kwargs = kwargs
            return [SimpleNamespace(boxes=[
                FakeBox([1, 2, 10, 20], 0.8, 3),
                FakeBox([2, 3, 11, 21], 0.1, 4),
            ])]

    monkeypatch.setattr(detection, 'YOLO', FakeYOLO)
    monkeypatch.setattr(detection.torch.cuda, 'is_available', lambda: False)
    detector = detection.YoloDetector('test.pt', conf=0.25)

    results = detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))

    assert results[0][:4] == [1.0, 2.0, 10.0, 20.0]
    assert results[0][4] == pytest.approx(0.8)
    assert results[0][5] == 3
    assert detector.device == 'cpu'
    assert detector.model.kwargs['conf'] == 0.15
    assert detector.model.kwargs['iou'] == 0.5


def test_detector_returns_empty_for_missing_frame(monkeypatch):
    monkeypatch.setattr(detection, 'YOLO', lambda weights: object())
    detector = detection.YoloDetector('test.pt')

    assert detector.detect(None) == []


def test_detector_falls_back_to_cpu_after_cuda_runtime_error(monkeypatch):
    class FakeYOLO:
        def __init__(self, weights):
            self.devices = []

        def __call__(self, frame, **kwargs):
            self.devices.append(kwargs['device'])
            if kwargs['device'] == 'cuda:0':
                raise RuntimeError('simulated CUDA failure')
            return [SimpleNamespace(boxes=[])]

    monkeypatch.setattr(detection, 'YOLO', FakeYOLO)
    monkeypatch.setattr(detection.torch.cuda, 'is_available', lambda: True)
    detector = detection.YoloDetector('test.pt')

    assert detector.detect(np.zeros((32, 32, 3), dtype=np.uint8)) == []
    assert detector.model.devices == ['cuda:0', 'cpu']
    assert detector.device == 'cpu'
