"""Streaming frame extraction strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from .config import SamplingConfig


@dataclass(frozen=True)
class FrameSample:
    frame_index: int
    timestamp: float
    frame: np.ndarray
    strategy: str
    reason: str


class FrameSampler:
    def __init__(self, config: SamplingConfig):
        self.config = config

    def samples(self, cap: cv2.VideoCapture) -> Iterator[FrameSample]:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        strategy = self.config.strategy
        if strategy not in {
            "every_n_frames",
            "every_seconds",
            "fps",
            "scene_change",
            "motion",
            "adaptive",
        }:
            raise ValueError(f"Unknown sampling strategy: {strategy}")

        previous_small: np.ndarray | None = None
        previous_selected = -10**9
        selected = 0
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            reason = self._reason(strategy, index, fps, frame, previous_small, previous_selected)
            small = _small_gray(frame)
            previous_small = small
            if reason:
                yield FrameSample(index, index / fps, frame, strategy, reason)
                selected += 1
                previous_selected = index
                if selected >= self.config.max_frames_per_video:
                    break
            index += 1

    def _reason(
        self,
        strategy: str,
        index: int,
        fps: float,
        frame: np.ndarray,
        previous_small: np.ndarray | None,
        previous_selected: int,
    ) -> str | None:
        if index - previous_selected < self.config.min_frame_gap:
            return None
        if strategy == "every_n_frames":
            return "frame_interval" if index % max(1, self.config.every_n_frames) == 0 else None
        if strategy == "every_seconds":
            step = max(1, round(fps * self.config.every_seconds))
            return "time_interval" if index % step == 0 else None
        if strategy == "fps":
            step = max(1, round(fps / max(self.config.fps, 0.001)))
            return "fps_sample" if index % step == 0 else None
        if previous_small is None:
            return "first_frame"
        diff = float(np.mean(cv2.absdiff(_small_gray(frame), previous_small)) / 255.0)
        if strategy == "scene_change":
            return "scene_change" if diff >= self.config.scene_threshold else None
        if strategy == "motion":
            return "motion" if diff >= self.config.motion_threshold else None
        if strategy == "adaptive":
            step = max(1, round(fps / max(self.config.fps, 0.001)))
            if index % step == 0:
                return "adaptive_interval"
            if diff >= min(self.config.scene_threshold, self.config.motion_threshold):
                return "adaptive_change"
        return None


def _small_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)

