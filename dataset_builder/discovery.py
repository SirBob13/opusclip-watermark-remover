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
    """Uses the current classical detector as a candidate generator."""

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
        return _dedupe_candidates(found, 0.0, self.config.max_candidates_per_frame * 6)


class YoloDiscoveryProvider:
    """Model-assisted candidate mining, optionally restricted by orientation."""

    def __init__(self, config: DiscoveryConfig):
        from src.yolo_detector import YoloDetector

        detector_config = DetectionConfig(
            model_path=str(config.model_path), model_device=config.model_device,
            model_confidence=config.model_confidence,
        )
        self.detector = YoloDetector(detector_config)
        self.orientations = set(config.model_orientations)
        self.limit = config.max_candidates_per_frame
        self.config = config

    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]:
        height, width = frame.shape[:2]
        found = []
        for item in self.detector.candidates(frame):
            if item.layout not in self.orientations:
                continue
            center_x = (item.x1 + item.x2) / 2 / max(width, 1)
            center_y = (item.y1 + item.y2) / 2 / max(height, 1)
            if not (self.config.model_roi_x1 <= center_x <= self.config.model_roi_x2
                    and self.config.model_roi_y1 <= center_y <= self.config.model_roi_y2):
                continue
            aspect = (item.y2 - item.y1) / max(1, item.x2 - item.x1)
            if item.layout == "vertical" and aspect < self.config.model_min_vertical_aspect:
                continue
            found.append(_from_detection(item, item.layout, "yolo_model"))
        return _dedupe_candidates(found, 0.0, self.limit)


class CombinedDiscoveryProvider:
    def __init__(self, providers: list[DiscoveryProvider], config: DiscoveryConfig):
        self.providers = providers
        self.config = config

    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]:
        found = []
        for provider in self.providers:
            found.extend(provider.candidates(frame))
        return _dedupe_candidates(found, 0.0, self.config.max_candidates_per_frame)


class BrightTextProvider:
    """Detector-independent candidate generator for bright low-saturation regions."""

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
                if bw < w * 0.012 or bh < h * 0.006 or bw > w * 0.55 or bh > h * 0.45 or area < 10:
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
        return _dedupe_candidates(candidates, 0.0, self.config.max_candidates_per_frame * 8)


class TemplateScanProvider:
    """Finds OpusClip-like regions by matching existing reference templates."""

    def __init__(self, config: DiscoveryConfig):
        self.config = config
        self.templates = _load_templates(config)

    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]:
        if not self.config.template_matching_enabled or not self.templates:
            return []
        bright = _bright_mask(frame, self.config)
        h, w = frame.shape[:2]
        found: list[WatermarkCandidate] = []
        for item in self.templates:
            for scale in _scales_for_template(item.mask.shape[1], item.mask.shape[0], w, h, item.orientation):
                tw = max(8, round(item.mask.shape[1] * scale))
                th = max(8, round(item.mask.shape[0] * scale))
                if tw >= w or th >= h:
                    continue
                templ = cv2.resize(item.mask, (tw, th), interpolation=cv2.INTER_AREA)
                result = cv2.matchTemplate(bright, templ, cv2.TM_CCOEFF_NORMED)
                for x, y, score in _match_peaks(result, self.config.template_match_threshold, limit=8):
                    pad_x = max(2, round(tw * 0.06))
                    pad_y = max(2, round(th * 0.06))
                    found.append(
                        WatermarkCandidate(
                            max(0, x - pad_x),
                            max(0, y - pad_y),
                            min(w, x + tw + pad_x),
                            min(h, y + th + pad_y),
                            float(score),
                            item.orientation,
                            "opusclip_template",
                        )
                    )
        return _dedupe_candidates(found, 0.0, self.config.max_candidates_per_frame * 8)


class OpusClipValidationProvider:
    """Confirms raw candidates against OpusClip-specific visual evidence."""

    def __init__(self, providers: list[DiscoveryProvider], config: DiscoveryConfig):
        self.providers = providers
        self.config = config
        self.templates = _load_templates(config)
        self.history: list[WatermarkCandidate] = []

    def candidates(self, frame: np.ndarray) -> list[WatermarkCandidate]:
        raw: list[WatermarkCandidate] = []
        for provider in self.providers:
            raw.extend(provider.candidates(frame))
        raw = _dedupe_candidates(raw, 0.0, self.config.max_candidates_per_frame * 12)
        accepted: list[WatermarkCandidate] = []
        for item in raw:
            scored = self._score(frame, item)
            if scored and scored.confidence >= self.config.min_confidence:
                accepted.append(scored)
        accepted = _suppress_horizontal_fragments(accepted)
        accepted = _dedupe_candidates(accepted, self.config.min_confidence, self.config.max_candidates_per_frame)
        if accepted:
            self.history.extend(accepted)
            self.history = self.history[-60:]
        return accepted

    def _score(self, frame: np.ndarray, item: WatermarkCandidate) -> WatermarkCandidate | None:
        item = self._best_refined_candidate(frame, item)
        h, w = frame.shape[:2]
        bw, bh = item.x2 - item.x1, item.y2 - item.y1
        if bw <= 0 or bh <= 0:
            return None
        relative_area = item.area / max(1, w * h)
        if relative_area < self.config.min_relative_area or relative_area > self.config.max_relative_area:
            return None
        if _subtitle_band_overlap(item, h) > self.config.max_subtitle_band_overlap:
            return None
        crop = frame[item.y1:item.y2, item.x1:item.x2]
        if crop.size == 0:
            return None
        template_score, template_orientation = _best_template_similarity(crop, self.templates, self.config)
        logo_score = _logo_component_score(crop, template_orientation or item.orientation, self.config)
        if template_score < self.config.min_template_score and logo_score < self.config.min_logo_component_score:
            return None
        if item.detector != "opusclip_template" and (
            template_score < self.config.non_template_min_similarity
            or logo_score < self.config.non_template_min_logo_score
        ):
            return None
        orientation = template_orientation or item.orientation
        if orientation == "horizontal" and logo_score < 0.25:
            return None
        if orientation == "horizontal" and (
            bw < w * self.config.min_horizontal_width_ratio or bh < h * self.config.min_horizontal_height_ratio
        ):
            return None
        if orientation == "vertical" and template_score < 0.45 and logo_score < 0.60:
            return None
        geometry_score = _geometry_score(bw, bh, orientation)
        appearance_score = _appearance_score(crop, orientation, self.config)
        position_score = _position_prior(item, w, h)
        temporal_score = _temporal_score(item, self.history)
        confidence = (
            self.config.template_weight * template_score
            + self.config.geometry_weight * geometry_score
            + self.config.appearance_weight * max(appearance_score, logo_score)
            + self.config.position_weight * position_score
            + self.config.temporal_weight * temporal_score
        )
        if item.detector == "opusclip_template":
            confidence += 0.08
        if orientation == "horizontal" and logo_score >= 0.75 and geometry_score >= 0.75 and template_score >= 0.12:
            confidence += 0.12
        confidence = float(np.clip(confidence, 0.0, 1.0))
        return WatermarkCandidate(item.x1, item.y1, item.x2, item.y2, confidence, orientation, f"opusclip_validated:{item.detector}")

    def _best_refined_candidate(self, frame: np.ndarray, item: WatermarkCandidate) -> WatermarkCandidate:
        original_ratio = (item.x2 - item.x1) / max(1, item.y2 - item.y1)
        if item.orientation == "horizontal" and original_ratio >= 2.2:
            original_crop = frame[item.y1:item.y2, item.x1:item.x2]
            if _logo_component_score(original_crop, "horizontal", self.config) >= 0.75:
                return item
        refined = _refine_candidate_box(frame, item, self.config)
        if refined == item:
            return item
        original_template, _ = _best_template_similarity(frame[item.y1:item.y2, item.x1:item.x2], self.templates, self.config)
        refined_template, _ = _best_template_similarity(frame[refined.y1:refined.y2, refined.x1:refined.x2], self.templates, self.config)
        original_logo = _logo_component_score(frame[item.y1:item.y2, item.x1:item.x2], item.orientation, self.config)
        refined_logo = _logo_component_score(frame[refined.y1:refined.y2, refined.x1:refined.x2], refined.orientation, self.config)
        return refined if refined_template + refined_logo * 0.5 >= original_template + original_logo * 0.5 else item


@dataclass(frozen=True)
class _Template:
    orientation: str
    gray: np.ndarray
    mask: np.ndarray


def make_discovery_provider(config: DiscoveryConfig) -> DiscoveryProvider:
    providers: list[DiscoveryProvider] = []
    if config.template_matching_enabled:
        providers.append(TemplateScanProvider(config))
    if config.use_existing_detector:
        providers.append(ExistingDetectorProvider(config))
    providers.append(BrightTextProvider(config))
    validated = OpusClipValidationProvider(providers, config)
    if config.model_path:
        return CombinedDiscoveryProvider([YoloDiscoveryProvider(config), validated], config)
    return validated


def _load_templates(config: DiscoveryConfig) -> list[_Template]:
    items: list[_Template] = []
    for orientation, path in (("horizontal", config.horizontal_template), ("vertical", config.vertical_template)):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        _, mask = cv2.threshold(image, 120, 255, cv2.THRESH_BINARY)
        if cv2.countNonZero(mask) == 0:
            continue
        items.append(_Template(orientation, image, mask))
    return items


def _bright_mask(frame: np.ndarray, config: DiscoveryConfig) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, config.bright_value_threshold), (180, config.saturation_threshold, 255))
    return cv2.GaussianBlur(mask, (3, 3), 0)


def _scales_for_template(template_w: int, template_h: int, frame_w: int, frame_h: int, orientation: str) -> list[float]:
    base = frame_w / 1080 if orientation == "horizontal" else frame_h / 1920
    if orientation == "horizontal":
        candidates = [0.35, 0.45, 0.55, 0.70, 0.85, 1.0, 1.2]
    else:
        candidates = [0.28, 0.36, 0.45, 0.55, 0.70, 0.85]
    return [max(0.15, base * item) for item in candidates]


def _match_peaks(result: np.ndarray, threshold: float, limit: int) -> list[tuple[int, int, float]]:
    peaks: list[tuple[int, int, float]] = []
    work = result.copy()
    for _ in range(limit):
        _, value, _, location = cv2.minMaxLoc(work)
        if value < threshold:
            break
        x, y = location
        peaks.append((x, y, float(value)))
        radius_x = max(8, result.shape[1] // 80)
        radius_y = max(8, result.shape[0] // 80)
        cv2.rectangle(work, (max(0, x - radius_x), max(0, y - radius_y)), (min(work.shape[1], x + radius_x), min(work.shape[0], y + radius_y)), -1, -1)
    return peaks


def _best_template_similarity(crop: np.ndarray, templates: list[_Template], config: DiscoveryConfig) -> tuple[float, str | None]:
    if not templates:
        return 0.0, None
    bright = _bright_mask(crop, config)
    best = 0.0
    orientation: str | None = None
    for item in templates:
        if crop.shape[1] < 8 or crop.shape[0] < 8:
            continue
        templ = cv2.resize(item.mask, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA)
        score = float(max(0.0, cv2.matchTemplate(bright, templ, cv2.TM_CCOEFF_NORMED)[0, 0]))
        if score > best:
            best, orientation = score, item.orientation
    return min(1.0, best), orientation


def _logo_component_score(crop: np.ndarray, orientation: str, config: DiscoveryConfig) -> float:
    mask = _bright_mask(crop, config)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    boxes = [cv2.boundingRect(contour) for contour in contours if cv2.contourArea(contour) >= 4]
    if not boxes:
        return 0.0
    crop_h, crop_w = crop.shape[:2]
    if orientation == "horizontal":
        left_components = 0
        text_components = 0
        for x, y, w, h in boxes:
            ratio = w / max(1, h)
            area = w * h
            if x < crop_w * 0.38 and 0.55 <= ratio <= 1.8 and area >= crop_w * crop_h * 0.015:
                left_components += 1
            if x > crop_w * 0.20 and h >= crop_h * 0.18 and area >= crop_w * crop_h * 0.004:
                text_components += 1
        return min(1.0, 0.55 * min(1, left_components) + 0.12 * min(4, text_components))
    tall = sum(1 for x, y, w, h in boxes if h > w * 1.8 and h >= crop_h * 0.10)
    roundish = sum(1 for x, y, w, h in boxes if 0.45 <= w / max(1, h) <= 1.7 and w * h >= crop_w * crop_h * 0.01)
    return min(1.0, 0.16 * min(4, tall) + 0.36 * min(1, roundish))


def _refine_candidate_box(frame: np.ndarray, item: WatermarkCandidate, config: DiscoveryConfig) -> WatermarkCandidate:
    frame_h, frame_w = frame.shape[:2]
    bw, bh = max(1, item.x2 - item.x1), max(1, item.y2 - item.y1)
    pad_x = max(24, round(bw * 3.2))
    pad_y = max(18, round(bh * 0.75))
    sx1, sy1 = max(0, item.x1 - pad_x), max(0, item.y1 - pad_y)
    sx2, sy2 = min(frame_w, item.x2 + pad_x), min(frame_h, item.y2 + pad_y)
    search = frame[sy1:sy2, sx1:sx2]
    if search.size == 0:
        return item
    mask = _bright_mask(search, config)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    linked = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(linked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    local_item = (item.x1 - sx1, item.y1 - sy1, item.x2 - sx1, item.y2 - sy1)
    horizontal = _horizontal_logo_box(search, mask, local_item, bw, bh, config)
    if horizontal is not None:
        hx1, hy1, hx2, hy2 = horizontal
        return WatermarkCandidate(sx1 + hx1, sy1 + hy1, sx1 + hx2, sy1 + hy2, item.confidence, "horizontal", item.detector)
    selected: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < max(12, search.shape[0] * search.shape[1] * 0.0004):
            continue
        if _rect_distance((x, y, x + w, y + h), local_item) > max(search.shape[0], search.shape[1]) * 0.28:
            continue
        if h > search.shape[0] * 0.88 and w < search.shape[1] * 0.10:
            continue
        selected.append((x, y, x + w, y + h))
    if not selected:
        return item
    band_y1 = max(0, local_item[1] - round(bh * 0.22))
    band_y2 = min(search.shape[0], local_item[3] + round(bh * 0.22))
    band_items = [
        box for box in selected
        if band_y1 <= (box[1] + box[3]) / 2 <= band_y2 and (box[3] - box[1]) <= max(bh * 0.95, 18)
    ]
    if len(band_items) >= 2:
        selected = band_items
    x1 = min(box[0] for box in selected) + sx1
    y1 = min(box[1] for box in selected) + sy1
    x2 = max(box[2] for box in selected) + sx1
    y2 = max(box[3] for box in selected) + sy1
    if x2 - x1 > bw * 1.6:
        y1 = max(sy1 + band_y1, y1)
        y2 = min(sy1 + band_y2, y2)
    x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
    x2, y2 = min(frame_w, x2 + 4), min(frame_h, y2 + 4)
    if x2 <= x1 or y2 <= y1:
        return item
    ratio = (x2 - x1) / max(1, y2 - y1)
    orientation = "horizontal" if ratio >= 1.2 else "vertical"
    return WatermarkCandidate(x1, y1, x2, y2, item.confidence, orientation, item.detector)


def _horizontal_logo_box(
    search: np.ndarray,
    mask: np.ndarray,
    local_item: tuple[int, int, int, int],
    item_width: int,
    item_height: int,
    config: DiscoveryConfig,
) -> tuple[int, int, int, int] | None:
    kernel_w = max(19, min(81, round(item_width * 1.1) | 1))
    kernel_h = max(5, min(17, round(item_height * 0.08) | 1))
    linked = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h)))
    contours, _ = cv2.findContours(linked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < item_width * 1.8 or h < max(12, item_height * 0.18):
            continue
        ratio = w / max(1, h)
        if ratio < 1.8 or ratio > 8.5:
            continue
        box = (x, y, x + w, y + h)
        if _rect_distance(box, local_item) > max(item_width * 2.3, item_height * 0.55):
            continue
        pad_x = max(5, round(w * 0.03))
        pad_y = max(5, round(h * 0.10))
        box = (max(0, x - pad_x), max(0, y - pad_y), min(search.shape[1], x + w + pad_x), min(search.shape[0], y + h + pad_y))
        crop = search[box[1]:box[3], box[0]:box[2]]
        logo_score = _logo_component_score(crop, "horizontal", config)
        if logo_score < 0.70:
            continue
        geometry = _geometry_score(box[2] - box[0], box[3] - box[1], "horizontal")
        distance_penalty = min(0.35, _rect_distance(box, local_item) / max(search.shape[0], search.shape[1], 1))
        score = logo_score * 0.65 + geometry * 0.35 - distance_penalty
        if best is None or score > best[0]:
            best = (score, box)
    return best[1] if best else None


def _rect_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax = (a[0] + a[2]) / 2
    ay = (a[1] + a[3]) / 2
    bx = (b[0] + b[2]) / 2
    by = (b[1] + b[3]) / 2
    if _rect_iou(a, b) > 0:
        return 0.0
    return float(np.hypot(ax - bx, ay - by))


def _rect_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    total = max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)
    return overlap / total


def _geometry_score(width: int, height: int, orientation: str) -> float:
    ratio = width / max(1, height)
    if orientation == "horizontal":
        return float(np.clip(1.0 - abs(ratio - 4.2) / 5.0, 0.0, 1.0))
    return float(np.clip(1.0 - abs(ratio - 0.32) / 0.75, 0.0, 1.0))


def _appearance_score(crop: np.ndarray, orientation: str, config: DiscoveryConfig) -> float:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, config.bright_value_threshold), (180, config.saturation_threshold, 255))
    density = cv2.countNonZero(bright) / max(1, bright.size)
    if density < 0.015 or density > 0.45:
        density_score = 0.0
    else:
        density_score = 1.0 - abs(density - 0.12) / 0.18
    edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 80, 180)
    edge_density = cv2.countNonZero(edges) / max(1, edges.size)
    edge_score = float(np.clip(1.0 - abs(edge_density - 0.08) / 0.14, 0.0, 1.0))
    return float(np.clip(0.65 * density_score + 0.35 * edge_score, 0.0, 1.0))


def _position_prior(item: WatermarkCandidate, frame_w: int, frame_h: int) -> float:
    cx = ((item.x1 + item.x2) / 2) / frame_w
    cy = ((item.y1 + item.y2) / 2) / frame_h
    corner = max(abs(cx - 0.5), abs(cy - 0.5)) * 2
    edge = max(1.0 - min(cx, 1 - cx, cy, 1 - cy) * 4, 0.0)
    center_ok = 0.35 if 0.32 <= cx <= 0.68 and 0.32 <= cy <= 0.68 else 0.0
    return float(np.clip(0.45 + 0.35 * edge + 0.20 * corner + center_ok, 0.0, 1.0))


def _temporal_score(item: WatermarkCandidate, history: list[WatermarkCandidate]) -> float:
    if not history:
        return 0.35
    best = max((_iou(item, other) for other in history[-20:]), default=0.0)
    return float(np.clip(0.35 + 0.65 * best, 0.0, 1.0))


def _subtitle_band_overlap(item: WatermarkCandidate, frame_h: int) -> float:
    band_y1 = int(frame_h * 0.62)
    band_y2 = int(frame_h * 0.90)
    overlap = max(0, min(item.y2, band_y2) - max(item.y1, band_y1)) * max(0, item.x2 - item.x1)
    return overlap / max(1, item.area)


def _from_detection(item: Detection, orientation: str, detector: str) -> WatermarkCandidate:
    ratio = (item.x2 - item.x1) / max(1, item.y2 - item.y1)
    inferred = "vertical" if ratio < 1.0 else "horizontal"
    return WatermarkCandidate(item.x1, item.y1, item.x2, item.y2, item.confidence, inferred if orientation == "unknown" else orientation, detector)


def _dedupe_candidates(items: list[WatermarkCandidate], threshold: float, limit: int) -> list[WatermarkCandidate]:
    kept: list[WatermarkCandidate] = []
    for item in sorted(items, key=lambda c: c.confidence, reverse=True):
        if item.confidence < threshold:
            continue
        if any(_iou(item, other) > 0.65 or _overlap_over_smaller(item, other) > 0.82 for other in kept):
            continue
        kept.append(item)
        if len(kept) >= limit:
            break
    return kept


def _suppress_horizontal_fragments(items: list[WatermarkCandidate]) -> list[WatermarkCandidate]:
    horizontals = [item for item in items if item.orientation == "horizontal" and (item.x2 - item.x1) >= (item.y2 - item.y1) * 1.8]
    if not horizontals:
        return items
    kept: list[WatermarkCandidate] = []
    for item in items:
        if item.orientation != "vertical":
            kept.append(item)
            continue
        is_fragment = False
        for horizontal in horizontals:
            horizontal_height = horizontal.y2 - horizontal.y1
            same_text_band = item.x1 >= horizontal.x1 and item.x2 <= horizontal.x2 and item.y2 >= horizontal.y1 - horizontal_height * 1.6
            if same_text_band and _iou(item, horizontal) > 0.08:
                is_fragment = True
                break
        if not is_fragment:
            kept.append(item)
    return kept


def _iou(a: WatermarkCandidate, b: WatermarkCandidate) -> float:
    x1, y1, x2, y2 = max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    total = max(1, a.area + b.area - overlap)
    return overlap / total


def _overlap_over_smaller(a: WatermarkCandidate, b: WatermarkCandidate) -> float:
    """Measure containment so partial boxes do not survive as extra labels."""
    x1, y1, x2, y2 = max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    return overlap / max(1, min(a.area, b.area))
