"""Duplicate filtering with pHash and SSIM."""
from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import cv2
import numpy as np

from .config import DuplicateConfig


@dataclass(frozen=True)
class DuplicateDecision:
    is_duplicate: bool
    matched_sample_id: str | None = None
    phash_distance: int | None = None
    ssim: float | None = None


class DuplicateFilter:
    def __init__(self, config: DuplicateConfig):
        self.config = config
        self._items: list[tuple[str, int, np.ndarray]] = []
        self._lock = Lock()

    def check(self, sample_id: str, image: np.ndarray) -> DuplicateDecision:
        with self._lock:
            if not self.config.enabled:
                self._items.append((sample_id, phash(image), comparable_gray(image, self.config.compare_size)))
                return DuplicateDecision(False)
            item_hash = phash(image)
            item_gray = comparable_gray(image, self.config.compare_size)
            for existing_id, existing_hash, existing_gray in self._items:
                distance = hamming(item_hash, existing_hash)
                if distance > self.config.phash_threshold:
                    continue
                score = ssim(item_gray, existing_gray)
                if score >= self.config.ssim_threshold:
                    return DuplicateDecision(True, existing_id, distance, score)
            self._items.append((sample_id, item_hash, item_gray))
            return DuplicateDecision(False)

    def add(self, sample_id: str, image: np.ndarray) -> None:
        with self._lock:
            self._items.append((sample_id, phash(image), comparable_gray(image, self.config.compare_size)))


def phash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low = dct[:8, :8].copy()
    values = low.flatten()[1:]
    median = float(np.median(values))
    bits = (low.flatten() > median).astype(np.uint8)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def comparable_gray(image: np.ndarray, size: int) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def ssim(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float32)
    right = right.astype(np.float32)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(left, (7, 7), 1.5)
    mu_y = cv2.GaussianBlur(right, (7, 7), 1.5)
    sigma_x = cv2.GaussianBlur(left * left, (7, 7), 1.5) - mu_x * mu_x
    sigma_y = cv2.GaussianBlur(right * right, (7, 7), 1.5) - mu_y * mu_y
    sigma_xy = cv2.GaussianBlur(left * right, (7, 7), 1.5) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-6)))
