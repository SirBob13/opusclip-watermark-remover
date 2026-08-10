"""Metadata creation for dataset samples."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .discovery import WatermarkCandidate
from .labels import WATERMARK_CLASS_ID, WATERMARK_CLASS_NAME, position_bucket
from .sampler import FrameSample


def sample_metadata(
    sample_id: str,
    source_video: Path,
    frame_sample: FrameSample,
    frame_shape: tuple[int, int, int],
    candidate: WatermarkCandidate,
    roi_box: tuple[int, int, int, int],
    expanded_box: tuple[int, int, int, int],
    files: dict[str, str],
    duplicate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = candidate.x1, candidate.y1, candidate.x2, candidate.y2
    duplicate_score = 0.0 if duplicate is None else duplicate.get("ssim") or duplicate.get("phash_distance")
    return {
        "sample_id": sample_id,
        "source_video": str(source_video.resolve()),
        "video_name": source_video.name,
        "frame_number": frame_sample.frame_index,
        "timestamp": frame_sample.timestamp,
        "image_resolution": {"width": width, "height": height},
        "watermark_present": True,
        "roi_coordinates": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "roi_size": {"width": x2 - x1, "height": y2 - y1},
        "padded_roi_coordinates": {"x1": roi_box[0], "y1": roi_box[1], "x2": roi_box[2], "y2": roi_box[3]},
        "expanded_roi_coordinates": {"x1": expanded_box[0], "y1": expanded_box[1], "x2": expanded_box[2], "y2": expanded_box[3]},
        "normalized_roi": {"x1": x1 / width, "y1": y1 / height, "x2": x2 / width, "y2": y2 / height},
        "label": {
            "format": "yolo_detection",
            "class_id": WATERMARK_CLASS_ID,
            "class_name": WATERMARK_CLASS_NAME,
        },
        "extraction_strategy": frame_sample.strategy,
        "extraction_reason": frame_sample.reason,
        "detector_confidence": candidate.confidence,
        "detector": candidate.detector,
        "watermark_orientation": candidate.orientation,
        "watermark_position": position_bucket(candidate, width, height),
        "duplicate_score": duplicate_score,
        "processing_date": datetime.now(timezone.utc).isoformat(),
        "files": files,
        "duplicate": duplicate,
    }
