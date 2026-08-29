"""Training label generation and validation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .discovery import WatermarkCandidate


WATERMARK_CLASS_ID = 0
WATERMARK_CLASS_NAME = "watermark"


@dataclass(frozen=True)
class LabelValidationIssue:
    sample_id: str
    path: str
    message: str


def write_yolo_detection_label(path: Path, candidate: WatermarkCandidate, image_width: int, image_height: int) -> None:
    """Write a YOLO detection label for one watermark box in the source frame."""
    x_center = ((candidate.x1 + candidate.x2) / 2) / image_width
    y_center = ((candidate.y1 + candidate.y2) / 2) / image_height
    width = (candidate.x2 - candidate.x1) / image_width
    height = (candidate.y2 - candidate.y1) / image_height
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{WATERMARK_CLASS_ID} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}\n", encoding="utf-8")


def validate_yolo_label(path: Path, sample_id: str) -> list[LabelValidationIssue]:
    issues: list[LabelValidationIssue] = []
    if not path.exists():
        return [LabelValidationIssue(sample_id, str(path), "label file is missing")]
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return [LabelValidationIssue(sample_id, str(path), "label file is empty")]
    for index, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            issues.append(LabelValidationIssue(sample_id, str(path), f"line {index} does not have 5 YOLO fields"))
            continue
        try:
            class_id = int(parts[0])
            values = [float(item) for item in parts[1:]]
        except ValueError:
            issues.append(LabelValidationIssue(sample_id, str(path), f"line {index} contains non-numeric fields"))
            continue
        if class_id != WATERMARK_CLASS_ID:
            issues.append(LabelValidationIssue(sample_id, str(path), f"line {index} has unexpected class id {class_id}"))
        if not all(0.0 <= value <= 1.0 for value in values):
            issues.append(LabelValidationIssue(sample_id, str(path), f"line {index} has coordinates outside 0..1"))
        if values[2] <= 0 or values[3] <= 0:
            issues.append(LabelValidationIssue(sample_id, str(path), f"line {index} has non-positive width or height"))
    return issues


def position_bucket(candidate: WatermarkCandidate, image_width: int, image_height: int) -> str:
    cx = ((candidate.x1 + candidate.x2) / 2) / image_width
    cy = ((candidate.y1 + candidate.y2) / 2) / image_height
    horizontal = "left" if cx < 0.33 else "right" if cx > 0.67 else "center"
    vertical = "top" if cy < 0.33 else "bottom" if cy > 0.67 else "middle"
    return "center" if horizontal == "center" and vertical == "middle" else f"{vertical}_{horizontal}"
