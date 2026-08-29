"""Pluggable local inpainting backend selection."""
from __future__ import annotations
from abc import ABC, abstractmethod
import cv2
import numpy as np
from .config import ProcessingConfig
from .utils import AppError

class InpaintingBackend(ABC):
    name: str
    @abstractmethod
    def inpaint(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray: ...
class OpenCVBackend(InpaintingBackend):
    name="OpenCV Telea"
    def __init__(self, config: ProcessingConfig | None = None):
        self.radius = max(1, getattr(config, "inpaint_radius", 3) if config else 3)
        self.feather_edges = bool(getattr(config, "feather_edges", False)) if config else False
        self.feather_kernel = max(3, getattr(config, "feather_kernel", 9) | 1) if config else 9
    def inpaint(self, frame:np.ndarray, mask:np.ndarray)->np.ndarray:
        if not cv2.countNonZero(mask):
            return frame
        repaired = cv2.inpaint(frame, mask, self.radius, cv2.INPAINT_TELEA)
        if not self.feather_edges:
            return repaired
        soft = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3,3),np.uint8), iterations=1), (self.feather_kernel,self.feather_kernel), 0)
        alpha = (soft.astype(np.float32) / 255.0)[:,:,None]
        alpha[mask > 0] = 1.0
        return np.clip(repaired.astype(np.float32) * alpha + frame.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
class LamaBackend(OpenCVBackend):
    name="LaMa (optional integration unavailable; OpenCV fallback)"
class ProPainterBackend(OpenCVBackend):
    name="ProPainter (optional integration unavailable; OpenCV fallback)"
def select_backend(requested: str, config: ProcessingConfig | None = None) -> InpaintingBackend:
    """Choose installed quality backends when integrated, otherwise working local OpenCV."""
    # Model adapters deliberately retain the same contract; no external upload is ever used.
    if requested in {"auto","opencv"}: return OpenCVBackend(config)
    if requested == "lama": return LamaBackend(config)
    if requested == "propainter": return ProPainterBackend(config)
    raise AppError(f"Unknown backend: {requested}")
