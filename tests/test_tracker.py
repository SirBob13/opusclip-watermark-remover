import numpy as np

from src.config import TrackingConfig
from src.detector import Detection
from src.tracker import DynamicWatermarkTracker, TrackingState


class FakeDetector:
    """Returns deterministic candidates encoded by the first frame pixel."""
    def __init__(self, local, global_candidates=None):
        self.local = local
        self.global_candidates = global_candidates or {}
        self.regions = []

    def candidates_in_region(self, frame, region):
        self.regions.append(region)
        return self.local.get(int(frame[0, 0, 0]), [])

    def candidates(self, frame):
        return self.global_candidates.get(int(frame[0, 0, 0]), [])


def frame(index):
    return np.full((100, 100, 3), index, np.uint8)


def box(y, index):
    return Detection(10, y, 30, y + 12, .95, index)


def test_prediction_and_local_search_follow_vertical_motion():
    detector = FakeDetector({0: [box(10, 0)], 1: [box(20, 1)], 2: [box(30, 2)]})
    tracker = DynamicWatermarkTracker(box(10, 0), detector, TrackingConfig(), (100, 100))
    tracker.update(frame(0), 0)
    tracker.update(frame(1), 1)
    found = tracker.update(frame(2), 2)
    assert found is not None and found.y1 == 30
    assert tracker.velocity_y > 0
    assert tracker.last_search_roi is not None
    assert tracker.last_search_roi[1] <= 30 <= tracker.last_search_roi[3]


def test_temporary_loss_recovers_without_freezing_old_box():
    detector = FakeDetector({0: [box(10, 0)], 1: [box(20, 1)], 3: [box(40, 3)]})
    tracker = DynamicWatermarkTracker(box(10, 0), detector, TrackingConfig(max_lost_frames=3), (100, 100))
    tracker.update(frame(0), 0)
    tracker.update(frame(1), 1)
    assert tracker.update(frame(2), 2) is None
    assert tracker.state == TrackingState.RECOVERING and tracker.lost_frames == 1
    recovered = tracker.update(frame(3), 3)
    assert recovered is not None and recovered.y1 == 40
    assert tracker.state == TrackingState.TRACKING and tracker.lost_frames == 0


def test_global_redetection_recovers_after_limit():
    detector = FakeDetector({0: [box(10, 0)]}, {2: [box(40, 2)]})
    tracker = DynamicWatermarkTracker(box(10, 0), detector, TrackingConfig(max_lost_frames=2), (100, 100))
    tracker.update(frame(0), 0)
    assert tracker.update(frame(1), 1) is None
    found = tracker.update(frame(2), 2)
    assert found is not None and found.y1 == 40
    assert tracker.state == TrackingState.TRACKING
