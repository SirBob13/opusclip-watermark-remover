"""Watermark discovery providers used by the dataset builder."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from src.config import DetectionConfig
from src.detector import Detection, WatermarkDetector

from .config import DiscoveryConfig


@dataclass(frozen=True)
class WatermarkCandidate:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    orientation: str
    detector: str

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def as_detection(self, frame_index: int = 0) -> Detection:
        return Detection(self.x1, self.y1, self.x2, self.y2, self.confidence, frame_index)


class DiscoveryProvider(Protocol):
    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]: ...


class ExistingDetectorProvider:
    """Uses the current classical detector as an assistant over multiple regions."""

    def __init__(self, config: DiscoveryConfig):
        self.config = config
        self.detector = WatermarkDetector(DetectionConfig(confidence_threshold=config.min_confidence))

    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]:
        found = [_from_detection(item, "unknown", "existing_detector") for item in self.detector.candidates(frame)]
        if self.config.scan_full_frame:
            h, w = frame.shape[:2]
            for row in range(max(1, self.config.grid_rows)):
                for col in range(max(1, self.config.grid_cols)):
                    region = (
                        round(col * w / self.config.grid_cols),
                        round(row * h / self.config.grid_rows),
                        round((col + 1) * w / self.config.grid_cols),
                        round((row + 1) * h / self.config.grid_rows),
                    )
                    found.extend(
                        _from_detection(item, "unknown", "existing_detector_grid")
                        for item in self.detector.candidates_in_region(frame, region)
                    )
        return _dedupe_candidates(found, self.config.min_confidence, self.config.max_candidates_per_frame)


class BrightTextProvider:
    """Detector-independent fallback for bright low-saturation watermark-like text."""

    def __init__(self, config: DiscoveryConfig):
        self.config = config

    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            (0, 0, self.config.bright_value_threshold),
            (180, self.config.saturation_threshold, 255),
        )
        scale = max(1, round(w / 700))
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((scale, scale), np.uint8))
        candidates: list[WatermarkCandidate] = []
        for vertical, kernel in (
            (False, cv2.getStructuringElement(cv2.MORPH_RECT, (scale * 15 + 1, scale * 3 + 1))),
            (True, cv2.getStructuringElement(cv2.MORPH_RECT, (scale * 3 + 1, scale * 15 + 1))),
        ):
            linked = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(linked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                if bw < w * 0.015 or bh < h * 0.008 or bw > w * 0.75 or bh > h * 0.75 or area < 10:
                    continue
                ratio = bw / max(bh, 1)
                if vertical:
                    shape = max(0.0, 1.0 - abs(ratio - 0.25) / 1.25)
                    orientation = "vertical"
                else:
                    shape = max(0.0, 1.0 - abs(ratio - 4.0) / 8.0)
                    orientation = "horizontal"
                fill = min(1.0, area / max(1.0, bw * bh * 0.28))
                confidence = float(np.clip(0.65 * shape + 0.35 * fill, 0.0, 1.0))
                candidates.append(WatermarkCandidate(x, y, x + bw, y + bh, confidence, orientation, "bright_text"))
        return _dedupe_candidates(candidates, self.config.min_confidence, self.config.max_candidates_per_frame)


class CompositeDiscoveryProvider:
    def __init__(self, providers: list[DiscoveryProvider], config: DiscoveryConfig):
        self.providers = providers
        self.config = config

    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]:
        found: list[WatermarkCandidate] = []
        for provider in self.providers:
            found.extend(provider.candidates(frame))
        return _dedupe_candidates(found, self.config.min_confidence, self.config.max_candidates_per_frame)


def make_discovery_provider(config: DiscoveryConfig) -> DiscoveryProvider:
    providers: list[DiscoveryProvider] = []
    if config.use_existing_detector:
        providers.append(ExistingDetectorProvider(config))
    providers.append(BrightTextProvider(config))
    return CompositeDiscoveryProvider(providers, config)


def _from_detection(item: Detection, orientation: str, detector: str) -> WatermarkCandidate:
    ratio = (item.x2 - item.x1) / max(1, item.y2 - item.y1)
    inferred = "vertical" if ratio < 1.0 else "horizontal"
    return WatermarkCandidate(item.x1, item.y1, item.x2, item.y2, item.confidence, inferred if orientation == "unknown" else orientation, detector)


def _dedupe_candidates(items: list[WatermarkCandidate], threshold: float, limit: int) -> list[WatermarkCandidate]:
    kept: list[WatermarkCandidate] = []
    for item in sorted(items, key=lambda c: c.confidence, reverse=True):
        if item.confidence < threshold:
            continue
        if any(_iou(item, other) > 0.65 for other in kept):
            continue
        kept.append(item)
        if len(kept) >= limit:
            break
    return kept


def _iou(a: WatermarkCandidate, b: WatermarkCandidate) -> float:
    x1, y1, x2, y2 = max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    total = max(1, a.area + b.area - overlap)
    return overlap / total

