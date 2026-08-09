"""Time-varying mask tracking from automatic or manual keyframes."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .detector import Detection
from .mask_generator import make_mask


@dataclass(frozen=True)
class DetectionTrack:
    """A series of manually selected watermark boxes at known video frames.

    Multiple boxes may be selected at each keyframe. Boxes of the same ordinal
    position are interpolated independently between keyframes, which supports a
    watermark that moves and changes from a horizontal to a vertical layout.
    """

    keyframes: list[tuple[int, list[Detection]]]

    @classmethod
    def static(cls, detection: Detection) -> "DetectionTrack":
        return cls([(detection.frame_index, [detection])])

    @property
    def frame_index(self) -> int:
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
                t = (frame_index-left_i) / (right_i-left_i)
                return [Detection(
                    round(a.x1 + (b.x1-a.x1)*t), round(a.y1 + (b.y1-a.y1)*t),
                    round(a.x2 + (b.x2-a.x2)*t), round(a.y2 + (b.y2-a.y2)*t),
                    1.0, frame_index,
                ) for a, b in zip(left, right)]
        return ordered[-1][1]


class MaskTracker:
    """Generates a consistent, time-varying union mask for a detection track."""

    def __init__(self, track: DetectionTrack, padding: int):
        self.track, self.padding = track, padding

    def mask_for(self, frame: np.ndarray, frame_index: int) -> np.ndarray:
        """Build the union of all tracked boxes for this frame."""
        mask = np.zeros(frame.shape[:2], np.uint8)
        for box in self.track.boxes_at(frame_index):
            mask = cv2.bitwise_or(mask, make_mask(frame, box, self.padding))
        return self.smooth(mask)

    @staticmethod
    def smooth(mask: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
