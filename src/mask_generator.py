"""Precise foreground mask generation constrained to a detected watermark box."""
from __future__ import annotations
import cv2
import numpy as np
from .detector import Detection

def make_mask(frame: np.ndarray, box: Detection, padding: int) -> np.ndarray:
    """Return an 8-bit mask of actual light watermark pixels plus controlled padding."""
    h,w=frame.shape[:2]; x1=max(0,box.x1-padding); y1=max(0,box.y1-padding); x2=min(w,box.x2+padding); y2=min(h,box.y2+padding)
    crop=frame[y1:y2,x1:x2]; hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    foreground=cv2.inRange(hsv,(0,0,145),(180,145,255))
    foreground=cv2.morphologyEx(foreground,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    # Tiny dilation protects anti-aliased white glyph edges, not the entire rectangle.
    foreground=cv2.dilate(foreground,np.ones((3,3),np.uint8),iterations=1)
    mask=np.zeros((h,w),np.uint8); mask[y1:y2,x1:x2]=foreground
    return mask
