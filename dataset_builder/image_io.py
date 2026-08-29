"""Unicode-safe OpenCV image writing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def write_image(path: Path, image: np.ndarray, params: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image, params or [])
    if not ok:
        raise OSError(f"OpenCV could not encode image: {path}")
    path.write_bytes(encoded.tobytes())
