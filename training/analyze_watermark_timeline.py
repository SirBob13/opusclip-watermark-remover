"""Measure vertical-to-horizontal OpusClip watermark timing across source videos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("clips"))
    parser.add_argument("--model", type=Path, default=Path("models/opusclip_yolo11n.pt"))
    parser.add_argument("--output", type=Path, default=Path("output/ai_review/timeline_analysis.json"))
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--confidence", type=float, default=.10)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    model = YOLO(args.model)
    videos = sorted(path for path in args.input.rglob("*") if path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm"})
    rows = [analyze(path, model, args) for path in videos]
    valid_vertical = [row["first_vertical_seconds"] for row in rows if row["first_vertical_seconds"] is not None]
    valid_horizontal = [row["first_horizontal_seconds"] for row in rows if row["first_horizontal_seconds"] is not None]
    report = {
        "settings": {"seconds": args.seconds, "sample_fps": args.fps, "confidence": args.confidence},
        "summary": {
            "videos": len(rows),
            "videos_with_vertical": len(valid_vertical),
            "videos_with_horizontal": len(valid_horizontal),
            "median_first_vertical_seconds": median(valid_vertical),
            "earliest_first_vertical_seconds": min(valid_vertical, default=None),
            "latest_first_vertical_seconds": max(valid_vertical, default=None),
            "median_first_horizontal_seconds": median(valid_horizontal),
        },
        "videos": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def analyze(path: Path, model: YOLO, args) -> dict:
    cap = cv2.VideoCapture(str(path))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(frame_count, round(args.seconds * source_fps))
    indices = np.unique(np.arange(0, limit, max(1, round(source_fps / args.fps)), dtype=int))
    events = []
    for start in range(0, len(indices), 24):
        batch_indices = indices[start:start + 24]
        frames = []
        readable = []
        for index in batch_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
                readable.append(int(index))
        if not frames:
            continue
        results = model.predict(frames, conf=args.confidence, imgsz=640, device=args.device, verbose=False, max_det=3)
        for index, frame, result in zip(readable, frames, results):
            height, width = frame.shape[:2]
            candidates = []
            for xyxy, confidence in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                x1, y1, x2, y2 = xyxy
                center_x = (x1 + x2) / 2 / max(width, 1)
                if center_x > .55:
                    continue
                orientation = "vertical" if y2 - y1 > x2 - x1 else "horizontal"
                candidates.append((float(confidence), orientation))
            if candidates:
                confidence, orientation = max(candidates)
                events.append({"frame": index, "seconds": index / source_fps,
                               "orientation": orientation, "confidence": confidence})
    cap.release()
    vertical = [event for event in events if event["orientation"] == "vertical"]
    horizontal = [event for event in events if event["orientation"] == "horizontal"]
    return {
        "video": path.name,
        "fps": source_fps,
        "first_vertical_seconds": vertical[0]["seconds"] if vertical else None,
        "last_vertical_seconds": vertical[-1]["seconds"] if vertical else None,
        "first_horizontal_seconds": horizontal[0]["seconds"] if horizontal else None,
        "events": events,
    }


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


if __name__ == "__main__":
    main()
