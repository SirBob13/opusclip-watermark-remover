"""Time-varying mask tracking from automatic or manual keyframes."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import cv2
import numpy as np

from .detector import Detection
from .mask_generator import make_mask
from .config import TrackingConfig


@dataclass(frozen=True)
class DetectionTrack:
    """A series of manually selected watermark boxes at known video frames.

    Multiple boxes may be selected at each keyframe. Boxes of the same ordinal
    position are interpolated independently between keyframes, which supports a
    watermark that moves and changes from a horizontal to a vertical layout.
    """

    keyframes: list[tuple[int, list[Detection]]]
    interpolate_layout_changes: bool = True

    @classmethod
    def static(cls, detection: Detection) -> "DetectionTrack":
        return cls([(detection.frame_index, [detection])])

    @property
    def frame_index(self) -> int:
        for index, boxes in sorted(self.keyframes, key=lambda item: item[0]):
            if boxes:
                return index
        return self.keyframes[0][0]

    def summary(self) -> str:
        count = sum(len(boxes) for _, boxes in self.keyframes)
        return f"Watermark track selected.\nKeyframes: {len(self.keyframes)}\nRegions: {count}"

    def boxes_at(self, frame_index: int) -> list[Detection]:
        """Linearly interpolate matched manual boxes at a requested frame."""
        ordered = sorted(self.keyframes, key=lambda item: item[0])
        if len(ordered) == 1 or frame_index <= ordered[0][0]:
            return ordered[0][1]
        if frame_index >= ordered[-1][0]:
            return ordered[-1][1]
        for (left_i, left), (right_i, right) in zip(ordered, ordered[1:]):
            if left_i <= frame_index <= right_i:
                # If a keyframe has a different number of boxes, use the closer
                # selection rather than inventing a correspondence.
                if len(left) != len(right):
                    return left if frame_index-left_i <= right_i-frame_index else right
                if not self.interpolate_layout_changes and any(a.layout != b.layout for a, b in zip(left, right)):
                    return left if frame_index-left_i <= right_i-frame_index else right
                t = (frame_index-left_i) / (right_i-left_i)
                return [Detection(
                    round(a.x1 + (b.x1-a.x1)*t), round(a.y1 + (b.y1-a.y1)*t),
                    round(a.x2 + (b.x2-a.x2)*t), round(a.y2 + (b.y2-a.y2)*t),
                    1.0, frame_index, a.layout if a.layout == b.layout else "unknown",
                ) for a, b in zip(left, right)]
        return ordered[-1][1]


class MaskTracker:
    """Generates a consistent, time-varying union mask for a detection track."""

    def __init__(self, track: DetectionTrack, config_or_padding):
        self.track, self.config_or_padding = track, config_or_padding

    def mask_for(self, frame: np.ndarray, frame_index: int) -> np.ndarray:
        """Build the union of all tracked boxes for this frame."""
        mask = np.zeros(frame.shape[:2], np.uint8)
        for box in self.track.boxes_at(frame_index):
            mask = cv2.bitwise_or(mask, make_mask(frame, box, self.config_or_padding))
        return self.smooth(mask)

    @staticmethod
    def smooth(mask: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


class TrackingState(str, Enum):
    TRACKING = "TRACKING"
    RECOVERING = "RECOVERING"
    LOST = "LOST"


class DynamicWatermarkTracker:
    """Stateful local tracker with bounded motion prediction and safe recovery."""

    def __init__(self, initial: Detection, detector: object, config: TrackingConfig, frame_shape: tuple[int, int]):
        self.detector, self.config = detector, config
        self.height, self.width = frame_shape
        self.previous_box: Detection | None = None
        self.current_box: Detection | None = initial
        self.previous_center: tuple[float, float] | None = None
        self.current_center = self._center(initial)
        self.velocity_x = 0.0
        self.velocity_y = 0.0
        self.confidence = initial.confidence
        self.lost_frames = 0
        self.state = TrackingState.TRACKING
        self.start_frame = initial.frame_index
        self.last_predicted: Detection | None = initial
        self.last_search_roi: tuple[int, int, int, int] | None = None
        self.last_expanded_roi: tuple[int, int, int, int] | None = None

    @staticmethod
    def _center(box: Detection) -> tuple[float, float]:
        return ((box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2)

    def _clamp_box(self, box: Detection) -> Detection:
        return Detection(max(0, box.x1), max(0, box.y1), min(self.width, box.x2), min(self.height, box.y2), box.confidence, box.frame_index)

    def predicted_box(self, frame_index: int) -> Detection | None:
        """Predict the next position from smoothed, resolution-bounded velocity."""
        if self.current_box is None:
            return None
        delta = max(1, frame_index - self.current_box.frame_index)
        dx = self.velocity_x * delta if self.config.prediction_enabled else 0.0
        dy = self.velocity_y * delta if self.config.prediction_enabled else 0.0
        box = self.current_box
        return self._clamp_box(Detection(round(box.x1 + dx), round(box.y1 + dy), round(box.x2 + dx), round(box.y2 + dy), self.confidence, frame_index))

    def _region(self, box: Detection, margin_x: float, margin_y: float) -> tuple[int, int, int, int]:
        return (max(0, round(box.x1 - self.width * margin_x)), max(0, round(box.y1 - self.height * margin_y)),
                min(self.width, round(box.x2 + self.width * margin_x)), min(self.height, round(box.y2 + self.height * margin_y)))

    @staticmethod
    def _iou(a: Detection, b: Detection) -> float:
        x1, y1, x2, y2 = max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)
        overlap = max(0, x2-x1) * max(0, y2-y1)
        total = max(1, (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - overlap)
        return overlap / total

    def _association_score(self, candidate: Detection, predicted: Detection, region: tuple[int, int, int, int]) -> float:
        px, py = self._center(predicted); cx, cy = self._center(candidate)
        diagonal = max(1.0, float(np.hypot(region[2]-region[0], region[3]-region[1])))
        position = max(0.0, 1.0 - np.hypot(cx-px, cy-py) / diagonal)
        old_area = max(1, (predicted.x2-predicted.x1)*(predicted.y2-predicted.y1))
        new_area = max(1, (candidate.x2-candidate.x1)*(candidate.y2-candidate.y1))
        size = min(old_area, new_area) / max(old_area, new_area)
        old_ratio = (predicted.x2-predicted.x1) / max(1, predicted.y2-predicted.y1)
        new_ratio = (candidate.x2-candidate.x1) / max(1, candidate.y2-candidate.y1)
        aspect = min(old_ratio, new_ratio) / max(old_ratio, new_ratio)
        appearance = .5 * size + .5 * aspect
        c = self.config
        return c.detection_weight*candidate.confidence + c.position_weight*position + c.appearance_weight*appearance

    def _select(self, candidates: list[Detection], predicted: Detection, region: tuple[int, int, int, int]) -> Detection | None:
        if not candidates:
            return None
        scored = [(self._association_score(item, predicted, region), item) for item in candidates]
        score, choice = max(scored, key=lambda item: item[0])
        return choice if score >= self.config.min_association_score else None

    def _apply(self, detection: Detection, frame_index: int, recovered: bool = False) -> Detection:
        detection.frame_index = frame_index
        new_center = self._center(detection)
        if self.current_box is not None:
            old_center = self.current_center
            gap = max(1, frame_index - self.current_box.frame_index)
            raw_x = (new_center[0] - old_center[0]) / gap
            raw_y = (new_center[1] - old_center[1]) / gap
            raw_x = float(np.clip(raw_x, -self.width*self.config.max_velocity_x, self.width*self.config.max_velocity_x))
            raw_y = float(np.clip(raw_y, -self.height*self.config.max_velocity_y, self.height*self.config.max_velocity_y))
            keep = self.config.velocity_smoothing
            self.velocity_x = keep*self.velocity_x + (1-keep)*raw_x
            self.velocity_y = keep*self.velocity_y + (1-keep)*raw_y
        self.previous_box, self.previous_center = self.current_box, self.current_center
        self.current_box, self.current_center = detection, new_center
        self.confidence, self.lost_frames, self.state = detection.confidence, 0, TrackingState.TRACKING
        if recovered:
            logging.info("Frame %s: re-detection success; tracking resumed.", frame_index)
        return detection

    def update(self, frame: np.ndarray, frame_index: int) -> Detection | None:
        """Track one sequential frame; never return a stale box after permanent loss."""
        if frame_index < self.start_frame:
            return None
        if self.current_box is None:
            candidates = self.detector.candidates(frame)
            if not candidates:
                self.state = TrackingState.LOST
                return None
            return self._apply(candidates[0], frame_index, recovered=True)
        predicted = self.predicted_box(frame_index)
        assert predicted is not None
        self.last_predicted = predicted
        self.last_search_roi = self._region(predicted, self.config.local_search_margin_x, self.config.local_search_margin_y)
        found = self._select(self.detector.candidates_in_region(frame, self.last_search_roi), predicted, self.last_search_roi)
        if found:
            return self._apply(found, frame_index)
        self.lost_frames += 1
        self.state = TrackingState.RECOVERING
        self.last_expanded_roi = self._region(predicted, self.config.expanded_search_margin_x, self.config.expanded_search_margin_y)
        if self.config.recovery_enabled:
            found = self._select(self.detector.candidates_in_region(frame, self.last_expanded_roi), predicted, self.last_expanded_roi)
            if found:
                return self._apply(found, frame_index, recovered=True)
        if self.lost_frames >= self.config.max_lost_frames and self.config.full_redetection_enabled:
            global_candidates = self.detector.candidates(frame)
            found = self._select(global_candidates, predicted, (0, 0, self.width, self.height))
            if found:
                return self._apply(found, frame_index, recovered=True)
            self.current_box = None
            self.state = TrackingState.LOST
            logging.warning("Watermark tracking lost after %s frames at frame %s.", self.lost_frames, frame_index)
        logging.info("Frame %s: state=%s lost_frames=%s", frame_index, self.state.value, self.lost_frames)
        return None
