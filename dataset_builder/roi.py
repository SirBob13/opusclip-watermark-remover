"""ROI, expanded crop, and mask extraction."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.mask_generator import make_mask

from .discovery import WatermarkCandidate


@dataclass(frozen=True)
class ExtractedSample:
    roi: np.ndarray
    expanded: np.ndarray
    mask: np.ndarray
    box: tuple[int, int, int, int]
    expanded_box: tuple[int, int, int, int]


def extract_sample(frame: np.ndarray, candidate: WatermarkCandidate, roi_padding: int, expanded_padding: int) -> ExtractedSample:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _expand((candidate.x1, candidate.y1, candidate.x2, candidate.y2), roi_padding, w, h)
    ex1, ey1, ex2, ey2 = _expand((candidate.x1, candidate.y1, candidate.x2, candidate.y2), expanded_padding, w, h)
    roi = frame[y1:y2, x1:x2].copy()
    expanded = frame[ey1:ey2, ex1:ex2].copy()
    full_mask = make_mask(frame, candidate.as_detection(), roi_padding)
    mask = full_mask[y1:y2, x1:x2].copy()
    return ExtractedSample(roi, expanded, mask, (x1, y1, x2, y2), (ex1, ey1, ex2, ey2))


def draw_candidate(frame: np.ndarray, candidate: WatermarkCandidate) -> np.ndarray:
    preview = frame.copy()
    cv2.rectangle(preview, (candidate.x1, candidate.y1), (candidate.x2, candidate.y2), (0, 0, 255), 2)
    label = f"{candidate.orientation} {candidate.confidence:.2f}"
    cv2.putText(preview, label, (candidate.x1, max(18, candidate.y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(preview, label, (candidate.x1, max(18, candidate.y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return preview


def _expand(box: tuple[int, int, int, int], padding: int, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return max(0, x1 - padding), max(0, y1 - padding), min(width, x2 + padding), min(height, y2 + padding)

