"""Pluggable local inpainting backend selection."""
from __future__ import annotations
from abc import ABC, abstractmethod
import cv2
import numpy as np
from .utils import AppError

class InpaintingBackend(ABC):
    name: str
    @abstractmethod
    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray: ...
class OpenCVBackend(InpaintingBackend):
    name="OpenCV Telea"
    def inpaint(self, frame:np.ndarray, mask:np.ndarray)->np.ndarray:
        return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
class LamaBackend(OpenCVBackend):
    name="LaMa (optional integration unavailable; OpenCV fallback)"
class ProPainterBackend(OpenCVBackend):
    name="ProPainter (optional integration unavailable; OpenCV fallback)"
def select_backend(requested: str) -> InpaintingBackend:
    """Choose installed quality backends when integrated, otherwise working local OpenCV."""
    # Model adapters deliberately retain the same contract; no external upload is ever used.
    if requested in {"auto","opencv"}: return OpenCVBackend()
    if requested == "lama": return LamaBackend()
    if requested == "propainter": return ProPainterBackend()
    raise AppError(f"Unknown backend: {requested}")
