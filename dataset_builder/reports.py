"""Dataset indexes, statistics, validation, and HTML report generation."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import csv
import html
import json

import cv2
import numpy as np

from .labels import validate_yolo_label
from .paths import DatasetPaths


INDEX_COLUMNS = [
    "image_path",
    "label_path",
    "mask_path",
    "metadata_path",
    "video_name",
    "frame_number",
    "timestamp",
    "image_width",
    "image_height",
    "watermark_present",
    "watermark_orientation",
    "watermark_position",
    "roi_x",
    "roi_y",
    "roi_width",
    "roi_height",
    "detector_confidence",
    "extraction_method",
    "duplicate_score",
    "processing_date",
]


def generate_report(state_data: dict[str, Any], paths: DatasetPaths) -> Path:
    paths.reports.mkdir(parents=True, exist_ok=True)
    paths.csv.mkdir(parents=True, exist_ok=True)
    samples = state_data.get("samples", [])
    duplicates = state_data.get("duplicates", [])
    videos = state_data.get("videos", {})
    validation = validate_dataset(samples)
    heatmap_path = paths.reports / "position_heatmap.png"
    _write_heatmap(samples, heatmap_path)
    stats = _stats(videos, samples, duplicates, validation)
    _write_index(samples, paths.csv / "dataset_index.csv")
    _write_summary(stats, paths.csv / "dataset_summary.csv")
    (paths.reports / "dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (paths.reports / "label_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    report = paths.reports / "processing_report.html"
    report.write_text(_html(stats, validation, heatmap_path.name), encoding="utf-8")
    return report


def validate_dataset(samples: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    for item in samples:
        sample_id = item.get("sample_id", "")
        files = item.get("files", {})
        for key in ("original_frame", "label", "metadata"):
            if key == "metadata":
                value = files.get("metadata") or item.get("metadata_path", "")
            else:
                value = files.get(key, "")
            if not value:
                issues.append({"sample_id": sample_id, "path": "", "message": f"{key} path is missing"})
                continue
            path = Path(value)
            if not path.exists():
                issues.append({"sample_id": sample_id, "path": str(path), "message": f"{key} file is missing"})
        label_path = files.get("label")
        if label_path:
            issues.extend(issue.__dict__ for issue in validate_yolo_label(Path(label_path), sample_id))
        roi = item.get("roi_coordinates", {})
        width = int(item.get("image_resolution", {}).get("width", 0))
        height = int(item.get("image_resolution", {}).get("height", 0))
        x1, y1, x2, y2 = (int(roi.get(name, 0)) for name in ("x1", "y1", "x2", "y2"))
        if width <= 0 or height <= 0:
            issues.append({"sample_id": sample_id, "path": "", "message": "image dimensions are invalid"})
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            issues.append({"sample_id": sample_id, "path": "", "message": "ROI is outside image bounds or empty"})
        relative_area = ((x2 - x1) * (y2 - y1)) / max(1, width * height)
        if relative_area <= 0:
            issues.append({"sample_id": sample_id, "path": "", "message": "ROI area is empty"})
        elif relative_area < 0.00008:
            issues.append({"sample_id": sample_id, "path": "", "message": "ROI is too small for a useful detection label"})
        elif relative_area > 0.12:
            issues.append({"sample_id": sample_id, "path": "", "message": "ROI is too large for an OpusClip watermark label"})
    return {
        "valid": not issues,
        "checked_samples": len(samples),
        "issue_count": len(issues),
        "issues": issues,
        "label_format": "yolo_detection",
        "future_exports": ["YOLO Detection", "YOLO Segmentation", "COCO", "Pascal VOC"],
    }


def _write_index(samples: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        for item in samples:
            writer.writerow(_index_row(item))


def _index_row(item: dict[str, Any]) -> dict[str, Any]:
    roi = item["roi_coordinates"]
    files = item.get("files", {})
    return {
        "image_path": files.get("original_frame", ""),
        "label_path": files.get("label", ""),
        "mask_path": files.get("mask", ""),
        "metadata_path": files.get("metadata", ""),
        "video_name": item.get("video_name", Path(item.get("source_video", "")).name),
        "frame_number": item.get("frame_number", ""),
        "timestamp": item.get("timestamp", ""),
        "image_width": item["image_resolution"]["width"],
        "image_height": item["image_resolution"]["height"],
        "watermark_present": item.get("watermark_present", True),
        "watermark_orientation": item.get("watermark_orientation", "unknown"),
        "watermark_position": item.get("watermark_position", "unknown"),
        "roi_x": roi["x1"],
        "roi_y": roi["y1"],
        "roi_width": roi["x2"] - roi["x1"],
        "roi_height": roi["y2"] - roi["y1"],
        "detector_confidence": item.get("detector_confidence", ""),
        "extraction_method": item.get("extraction_strategy", ""),
        "duplicate_score": item.get("duplicate_score", 0),
        "processing_date": item.get("processing_date", ""),
    }


def _write_summary(stats: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in stats.items():
            writer.writerow([key, json.dumps(value) if isinstance(value, (dict, list)) else value])


def _stats(
    videos: dict[str, Any],
    samples: list[dict[str, Any]],
    duplicates: list[dict[str, Any]],
    validation: dict[str, Any],
) -> dict[str, Any]:
    processed = sum(1 for item in videos.values() if item.get("status") == "done")
    extracted_frames = sum(int(item.get("frames_seen", 0)) for item in videos.values())
    orientations = Counter(item.get("watermark_orientation", "unknown") for item in samples)
    positions = Counter(item.get("watermark_position", "unknown") for item in samples)
    resolutions = Counter(f"{item['image_resolution']['width']}x{item['image_resolution']['height']}" for item in samples)
    confidences = [float(item.get("detector_confidence", 0)) for item in samples]
    sizes = [
        (item["roi_coordinates"]["x2"] - item["roi_coordinates"]["x1"]) * (item["roi_coordinates"]["y2"] - item["roi_coordinates"]["y1"])
        for item in samples
    ]
    return {
        "training_ready": bool(samples) and validation["valid"],
        "total_videos": len(videos),
        "processed_videos": processed,
        "extracted_frames": extracted_frames,
        "extracted_watermark_samples": len(samples),
        "duplicates": len(duplicates),
        "duplicate_percentage": (len(duplicates) / max(1, len(samples) + len(duplicates))) * 100,
        "average_watermark_size": float(np.mean(sizes)) if sizes else 0.0,
        "orientation_counts": dict(orientations),
        "position_counts": dict(positions),
        "resolution_distribution": dict(resolutions),
        "confidence_distribution": {
            "min": min(confidences) if confidences else 0,
            "max": max(confidences) if confidences else 0,
            "average": float(np.mean(confidences)) if confidences else 0,
        },
        "label_validation": {
            "valid": validation["valid"],
            "checked_samples": validation["checked_samples"],
            "issue_count": validation["issue_count"],
        },
        "supported_future_exports": ["YOLO Detection", "YOLO Segmentation", "COCO", "Pascal VOC"],
    }


def _write_heatmap(samples: list[dict[str, Any]], path: Path) -> None:
    heat = np.zeros((200, 200), np.float32)
    for item in samples:
        roi = item["normalized_roi"]
        x1, y1 = round(roi["x1"] * 199), round(roi["y1"] * 199)
        x2, y2 = round(roi["x2"] * 199), round(roi["y2"] * 199)
        heat[max(0, y1):min(200, y2 + 1), max(0, x1):min(200, x2 + 1)] += 1
    if heat.max() > 0:
        heat = heat / heat.max()
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(path), cv2.resize(colored, (600, 600), interpolation=cv2.INTER_NEAREST))


def _html(stats: dict[str, Any], validation: dict[str, Any], heatmap_name: str) -> str:
    rows = "".join(f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>" for key, value in stats.items())
    issues = "".join(
        f"<li><strong>{html.escape(str(item.get('sample_id', '')))}</strong>: {html.escape(str(item.get('message', '')))}</li>"
        for item in validation.get("issues", [])[:100]
    ) or "<li>No label inconsistencies detected.</li>"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Dataset Builder Processing Report</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #172033; }}
    table {{ border-collapse: collapse; min-width: 620px; }}
    th, td {{ border: 1px solid #d7dce8; padding: 10px 12px; text-align: left; vertical-align: top; }}
    th {{ background: #f3f6fb; }}
    img {{ max-width: 600px; border: 1px solid #d7dce8; }}
    .ready {{ color: #137333; font-weight: 700; }}
    .blocked {{ color: #a50e0e; font-weight: 700; }}
  </style>
</head>
<body>
  <h1>Dataset Builder Processing Report</h1>
  <p class="{'ready' if stats['training_ready'] else 'blocked'}">Training ready: {stats['training_ready']}</p>
  <table>{rows}</table>
  <h2>Watermark Position Heatmap</h2>
  <img src="{html.escape(heatmap_name)}" alt="Watermark position heatmap">
  <h2>Label Validation</h2>
  <ul>{issues}</ul>
</body>
</html>
"""
