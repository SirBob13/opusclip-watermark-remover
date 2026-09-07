"""Precise foreground mask generation constrained to a detected watermark box."""
from __future__ import annotations
import cv2
import numpy as np
from .config import DetectionConfig
from .detector import Detection

def make_mask(frame: np.ndarray, box: Detection, config_or_padding: DetectionConfig | int) -> np.ndarray:
    """Return a stable logo-pixel mask without repainting the whole selected ROI."""
    if isinstance(config_or_padding, DetectionConfig):
        config = config_or_padding
        padding = config.padding
        value_threshold = config.mask_value_threshold
        saturation_threshold = config.mask_saturation_threshold
        adaptive_offset = config.mask_adaptive_offset
        close_kernel = max(3, config.mask_close_kernel | 1)
        dilate_iterations = max(0, config.mask_dilate_iterations)
        channel_tolerance = config.mask_channel_tolerance
    else:
        padding = int(config_or_padding)
        value_threshold = 128
        saturation_threshold = 175
        adaptive_offset = 18
        close_kernel = 5
        dilate_iterations = 2
        channel_tolerance = 70

    h,w=frame.shape[:2]; x1=max(0,box.x1-padding); y1=max(0,box.y1-padding); x2=min(w,box.x2+padding); y2=min(h,box.y2+padding)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((h,w),np.uint8)
    crop=frame[y1:y2,x1:x2]; hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    saturation = hsv[:,:,1]
    value = hsv[:,:,2]
    channel_spread = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    local = cv2.GaussianBlur(value, (0, 0), sigmaX=max(3, min(crop.shape[:2]) / 18))
    percentile = float(np.percentile(value, 72))
    threshold = min(245, max(value_threshold, round(percentile + adaptive_offset)))
    bright = value >= threshold
    contrast = value.astype(np.int16) - local.astype(np.int16) >= adaptive_offset
    pale = saturation <= saturation_threshold
    neutral = channel_spread <= channel_tolerance
    foreground = np.where(pale & neutral & bright & (contrast | (value >= 235)), 255, 0).astype(np.uint8)
    vertical = (box.y2 - box.y1) > (box.x2 - box.x1)
    if vertical:
        foreground = np.ascontiguousarray(foreground.T)
    foreground = _keep_reasonable_components(foreground)
    foreground = _keep_dominant_text_band(foreground)
    foreground = _keep_dominant_horizontal_cluster(foreground)
    if vertical:
        foreground = np.ascontiguousarray(foreground.T)
    foreground=cv2.morphologyEx(foreground,cv2.MORPH_CLOSE,np.ones((close_kernel,close_kernel),np.uint8))
    if dilate_iterations:
        foreground=cv2.dilate(foreground,np.ones((3,3),np.uint8),iterations=dilate_iterations)
    mask=np.zeros((h,w),np.uint8); mask[y1:y2,x1:x2]=foreground
    return mask

def _keep_reasonable_components(mask: np.ndarray) -> np.ndarray:
    """Drop broad background patches while keeping separated logo glyphs."""
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    kept=np.zeros_like(mask)
    area_total=max(1,mask.shape[0]*mask.shape[1])
    min_area=max(3,round(area_total*.00012))
    max_area=round(area_total*.80)
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour); area=cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        if w > mask.shape[1]*.95 and h > mask.shape[0]*.75:
            continue
        component=mask[y:y+h,x:x+w]
        fill_ratio=float(np.count_nonzero(component))/max(1,w*h)
        aspect = w / max(1, h)
        if fill_ratio > .86 and aspect > 2.4 and h < mask.shape[0]*.45 and w > mask.shape[1]*.65:
            continue
        cv2.drawContours(kept,[contour],-1,255,-1)
    return kept

def _keep_dominant_text_band(mask: np.ndarray) -> np.ndarray:
    rows = np.count_nonzero(mask, axis=1)
    if rows.max(initial=0) == 0:
        return mask
    threshold = max(2, int(rows.max() * .18), int(mask.shape[1] * .015))
    segments: list[tuple[int,int,int]] = []
    start: int | None = None
    score = 0
    for index, count in enumerate(rows):
        if count >= threshold:
            if start is None:
                start = index
                score = 0
            score += int(count)
        elif start is not None:
            segments.append((start, index, score))
            start = None
    if start is not None:
        segments.append((start, len(rows), score))
    if not segments:
        return mask
    y1,y2,_ = max(segments, key=lambda item: item[2])
    pad = max(3, round((y2-y1) * .20))
    y1=max(0,y1-pad); y2=min(mask.shape[0],y2+pad)
    return _components_intersecting(mask, (0, y1, mask.shape[1], y2))

def _keep_dominant_horizontal_cluster(mask: np.ndarray) -> np.ndarray:
    cols = np.count_nonzero(mask, axis=0)
    if cols.max(initial=0) == 0:
        return mask
    threshold = max(2, int(cols.max() * .16), int(mask.shape[0] * .055))
    active = cols >= threshold
    gap_limit = max(18, round(mask.shape[1] * .075))
    start: int | None = None
    last_active: int | None = None
    segments: list[tuple[int, int, int]] = []
    for index, is_active in enumerate(active):
        if is_active:
            if start is None:
                start = index
            last_active = index
        elif start is not None and last_active is not None and index - last_active > gap_limit:
            segments.append((start, last_active + 1, int(cols[start:last_active + 1].sum())))
            start = None
            last_active = None
    if start is not None and last_active is not None:
        segments.append((start, last_active + 1, int(cols[start:last_active + 1].sum())))
    if not segments:
        return mask
    x1, x2, _ = max(segments, key=lambda item: item[2] + (item[1] - item[0]) * 8)
    pad = max(6, round((x2 - x1) * .035))
    x1 = max(0, x1 - pad)
    x2 = min(mask.shape[1], x2 + pad)
    return _components_intersecting(mask, (x1, 0, x2, mask.shape[0]))


def _components_intersecting(mask: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    # Keep complete glyphs: slicing a text band can leave the top of the logo behind.
    _, labels = cv2.connectedComponents(mask)
    x1, y1, x2, y2 = region
    selected = np.unique(labels[y1:y2, x1:x2])
    selected = selected[selected != 0]
    return np.where(np.isin(labels, selected), 255, 0).astype(np.uint8)
