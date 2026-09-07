import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.config import DetectionConfig
from src.utils import AppError
from src.yolo_detector import YoloDetector


class Tensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def test_missing_weights_has_actionable_error(tmp_path):
    with pytest.raises(AppError, match="weights not found"):
        YoloDetector(DetectionConfig(model_path=str(tmp_path / "missing.pt")))


def test_prediction_maps_full_frame_boxes_and_filters_other_classes(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.touch()
    calls = []

    class Model:
        def __init__(self, path):
            assert path == str(weights)

        def predict(self, frame, **kwargs):
            calls.append(kwargs)
            boxes = SimpleNamespace(xyxy=Tensor([[10, 10, 70, 30], [12, 20, 30, 90], [0, 0, 10, 10]]),
                                    conf=Tensor([.8, .95, .99]), cls=Tensor([0, 0, 1]))
            return [SimpleNamespace(boxes=boxes)]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model))
    detector = YoloDetector(DetectionConfig(model_path=str(weights), model_device="0"))
    boxes = detector.candidates(np.zeros((100, 100, 3), np.uint8))
    assert len(boxes) == 2
    assert [box.layout for box in boxes] == ["vertical", "horizontal"]
    assert boxes[0].y2 == 90
    assert calls[0]["device"] == "0"
    assert calls[0]["imgsz"] == 640
