"""Dataset statistics and HTML report generation."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import html
import json

import cv2
import numpy as np


def generate_report(state_data: dict[str, Any], reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    samples = state_data.get("samples", [])
    duplicates = state_data.get("duplicates", [])
    videos = state_data.get("videos", {})
    heatmap_path = reports_dir / "position_heatmap.png"
    _write_heatmap(samples, heatmap_path)
    stats = _stats(videos, samples, duplicates)
    report = reports_dir / "index.html"
    report.write_text(_html(stats, heatmap_path.name), encoding="utf-8")
    (reports_dir / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return report


def _stats(videos: dict[str, Any], samples: list[dict[str, Any]], duplicates: list[dict[str, Any]]) -> dict[str, Any]:
    processed = sum(1 for item in videos.values() if item.get("status") == "done")
    orientations = Counter(item.get("watermark_orientation", "unknown") for item in samples)
    resolutions = Counter(f"{item['image_resolution']['width']}x{item['image_resolution']['height']}" for item in samples)
    confidences = [float(item.get("detector_confidence", 0)) for item in samples]
    sizes = [
        (item["roi_coordinates"]["x2"] - item["roi_coordinates"]["x1"]) * (item["roi_coordinates"]["y2"] - item["roi_coordinates"]["y1"])
        for item in samples
    ]
    return {
        "total_videos": len(videos),
        "processed_videos": processed,
        "extracted_watermark_samples": len(samples),
        "duplicates": len(duplicates),
        "duplicate_percentage": (len(duplicates) / max(1, len(samples) + len(duplicates))) * 100,
        "average_watermark_size": float(np.mean(sizes)) if sizes else 0.0,
        "orientation_counts": dict(orientations),
        "resolution_distribution": dict(resolutions),
        "confidence": {
            "min": min(confidences) if confidences else 0,
            "max": max(confidences) if confidences else 0,
            "average": float(np.mean(confidences)) if confidences else 0,
        },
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


def _html(stats: dict[str, Any], heatmap_name: str) -> str:
    rows = "".join(f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>" for key, value in stats.items())
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Dataset Builder Report</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #172033; }}
    table {{ border-collapse: collapse; min-width: 620px; }}
    th, td {{ border: 1px solid #d7dce8; padding: 10px 12px; text-align: left; vertical-align: top; }}
    th {{ background: #f3f6fb; }}
    img {{ max-width: 600px; border: 1px solid #d7dce8; }}
  </style>
</head>
<body>
  <h1>Dataset Builder Report</h1>
  <table>{rows}</table>
  <h2>Watermark Position Heatmap</h2>
  <img src="{html.escape(heatmap_name)}" alt="Watermark position heatmap">
</body>
</html>
"""

