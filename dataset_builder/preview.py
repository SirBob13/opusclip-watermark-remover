"""Preview image generation."""
from __future__ import annotations

import cv2
import numpy as np

from .discovery import WatermarkCandidate
from .roi import draw_candidate


def make_preview(frame: np.ndarray, crop: np.ndarray, candidate: WatermarkCandidate) -> np.ndarray:
    annotated = draw_candidate(frame, candidate)
    h = annotated.shape[0]
    crop_panel = _fit_panel(crop, h, max(220, annotated.shape[1] // 3))
    return np.hstack([annotated, crop_panel])


def _fit_panel(image: np.ndarray, height: int, width: int) -> np.ndarray:
    panel = np.zeros((height, width, 3), np.uint8)
    if image.size == 0:
        return panel
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    panel[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return panel

