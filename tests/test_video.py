import numpy as np

from src.config import AppConfig
from src.detector import Detection
from src.gpu import get_gpu_info
from src.video_processor import VideoProcessor


def test_gpu_query_is_safe():
    assert isinstance(get_gpu_info().available,bool)


class _FakeCapture:
    def __init__(self):
        self.index = 0

    def set(self, _kind, value):
        self.index = int(value)

    def read(self):
        return True, np.zeros((100, 100, 3), dtype=np.uint8)


class _TimelineDetector:
    def __init__(self, capture):
        self.capture = capture

    def candidates(self, _frame):
        if 40 <= self.capture.index <= 60:
            return [Detection(5, 10, 20, 70, .95, self.capture.index, "vertical")]
        return []


def test_automatic_timeline_applies_configured_preroll_and_postroll():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.frames = 101
    processor.fps = 10.0
    processor.cap = _FakeCapture()
    processor.config = AppConfig()
    processor.config.detection.model_path = "model.pt"
    processor.config.detection.auto_track_samples_per_second = 1.0
    processor.config.detection.auto_track_preroll_seconds = .5
    processor.config.detection.auto_track_postroll_seconds = .7
    processor.config.detection.auto_track_min_segment_seconds = .1
    processor.config.detection.auto_track_intro_prediction = False

    track = processor._automatic_timeline_track(_TimelineDetector(processor.cap))

    assert track is not None
    assert track.boxes_at(38) == []
    assert track.boxes_at(39)[0].layout == "vertical"
    assert track.boxes_at(62)[0].layout == "vertical"
    assert track.boxes_at(63) == []


def test_automatic_timeline_predicts_confirmed_vertical_intro_before_detection():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.frames = 101
    processor.fps = 10.0
    processor.cap = _FakeCapture()
    processor.config = AppConfig()
    processor.config.detection.model_path = "model.pt"
    processor.config.detection.auto_track_samples_per_second = 1.0
    processor.config.detection.auto_track_intro_start_seconds = 2.5
    processor.config.detection.auto_track_intro_max_detection_seconds = 6.0
    processor.config.detection.auto_track_min_segment_seconds = .1

    track = processor._automatic_timeline_track(_TimelineDetector(processor.cap))

    assert track is not None
    assert track.boxes_at(24) == []
    assert track.boxes_at(25)[0].layout == "vertical"
