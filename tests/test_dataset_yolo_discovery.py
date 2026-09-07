import numpy as np

from dataset_builder.config import DiscoveryConfig
from dataset_builder.discovery import YoloDiscoveryProvider
from src.detector import Detection


def test_yolo_dataset_provider_can_mine_vertical_only(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.touch()

    class FakeYoloDetector:
        def __init__(self, config):
            assert config.model_confidence == .15

        def candidates(self, frame):
            return [Detection(2, 3, 20, 80, .4, layout="vertical"),
                    Detection(3, 4, 80, 20, .9, layout="horizontal")]

    monkeypatch.setattr("src.yolo_detector.YoloDetector", FakeYoloDetector)
    provider = YoloDiscoveryProvider(DiscoveryConfig(
        model_path=weights, model_confidence=.15, model_orientations=("vertical",),
    ))
    found = provider.candidates(np.zeros((100, 100, 3), np.uint8))
    assert len(found) == 1
    assert found[0].orientation == "vertical"
    assert found[0].detector == "yolo_model"


def test_yolo_dataset_provider_rejects_vertical_shapes_outside_mining_roi(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.touch()

    class FakeYoloDetector:
        def __init__(self, _config):
            pass

        def candidates(self, _frame):
            return [Detection(60, 5, 70, 65, .8, layout="vertical")]

    monkeypatch.setattr("src.yolo_detector.YoloDetector", FakeYoloDetector)
    provider = YoloDiscoveryProvider(DiscoveryConfig(
        model_path=weights, model_orientations=("vertical",), model_roi_x2=.35,
        model_min_vertical_aspect=1.5,
    ))

    assert provider.candidates(np.zeros((100, 100, 3), np.uint8)) == []
