"""Detection preview artifacts."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
def save_preview(frame: np.ndarray, mask: np.ndarray, directory: Path) -> None:
    directory.mkdir(parents=True,exist_ok=True)
    overlay=frame.copy(); overlay[mask>0]=(0,0,255)
    blended=cv2.addWeighted(frame,.65,overlay,.35,0)
    cv2.imwrite(str(directory/"frame_original.jpg"),frame)
    cv2.imwrite(str(directory/"frame_mask.jpg"),mask)
    cv2.imwrite(str(directory/"frame_overlay.jpg"),blended)
