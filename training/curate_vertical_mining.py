"""Reject unsafe pseudo-labels from a completed vertical Dataset Builder run."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_builder.curate import reject_sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--max-center-x", type=float, default=.35)
    parser.add_argument("--max-center-y", type=float, default=.85)
    parser.add_argument("--min-aspect", type=float, default=1.5)
    parser.add_argument("--neighbor-seconds", type=float, default=.5)
    args = parser.parse_args()

    state_path = args.dataset / "cache/state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    by_video = defaultdict(list)
    for sample in state.get("samples", []):
        by_video[sample["video_name"]].append(sample)
    reject = {}
    for items in by_video.values():
        items.sort(key=lambda item: item["timestamp"])
        for index, item in enumerate(items):
            roi = item["normalized_roi"]
            width = roi["x2"] - roi["x1"]
            height = roi["y2"] - roi["y1"]
            center_x = (roi["x1"] + roi["x2"]) / 2
            center_y = (roi["y1"] + roi["y2"]) / 2
            if center_x > args.max_center_x or center_y > args.max_center_y or height / max(width, 1e-9) < args.min_aspect:
                reject[item["sample_id"]] = "outside vertical OpusClip mining geometry"
                continue
            neighbors = items[max(0, index - 1):index] + items[index + 1:index + 2]
            if not any(abs(other["timestamp"] - item["timestamp"]) <= args.neighbor_seconds for other in neighbors):
                reject[item["sample_id"]] = "isolated low-confidence pseudo-label"
    for sample_id, reason in reject.items():
        reject_sample(args.dataset, sample_id, reason)
    print(json.dumps({"reviewed": sum(map(len, by_video.values())), "rejected": len(reject),
                      "retained": sum(map(len, by_video.values())) - len(reject)}, indent=2))


if __name__ == "__main__":
    main()
