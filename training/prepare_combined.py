"""Combine indexed Builder samples and reviewed manual captures, grouped by video."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

from PIL import Image


def video_group(name):
    return re.sub(r"[^a-z0-9]", "", Path(name).stem.lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--builder", type=Path, default=Path("dataset_opus_ai"))
    parser.add_argument("--extra-builder", type=Path, action="append", default=[],
                        help="Additional reviewed Dataset Builder roots to merge")
    parser.add_argument("--manual", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("yolo_opus_combined"))
    parser.add_argument("--exclusions", type=Path, default=Path("training/review_exclusions.json"))
    parser.add_argument("--vertical-repeat", type=int, default=4,
                        help="Repeat vertical training examples to reduce orientation imbalance")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new directory to preserve previous exports.")
    excluded = set(json.loads(args.exclusions.read_text())["images"])
    samples = []
    manual = {}
    for line in (args.manual / "metadata.jsonl").read_text().splitlines():
        row = json.loads(line)
        manual[row["image"]] = row
    for row in manual.values():
        image, label = args.manual / row["image"], args.manual / row["label"]
        if image.name not in excluded and image.is_file() and label.is_file():
            samples.append((image, label, video_group(row["source_video"]), "manual", row["frame_index"]))
    for builder in [args.builder, *args.extra_builder]:
        with (builder / "csv/dataset_index.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                image, label = Path(row["image_path"]), Path(row["label_path"])
                if not image.is_file() or not label.is_file():
                    raise ValueError(f"Missing indexed sample: {image}")
                origin = "builder" if builder == args.builder else f"builder:{builder.name}"
                samples.append((image, label, video_group(row["video_name"]), origin, int(row["frame_number"])))
    # Manual annotations win when both sources contain the same video/frame.
    unique, seen = [], set()
    for sample in samples:
        key = (sample[2], sample[4])
        if key not in seen:
            seen.add(key)
            unique.append(sample)
    groups = sorted({s[2] for s in unique}, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    count = len(groups)
    if count < 3:
        raise ValueError("Need at least three video groups")
    ntest = max(1, round(count * .15))
    nval = max(1, round(count * .15))
    assignments = {group: "test" if i < ntest else "val" if i < ntest+nval else "train"
                   for i, group in enumerate(groups)}
    counts = Counter()
    manifest = []
    for image, label, group, origin, frame in unique:
        split = assignments[group]
        with Image.open(image) as im:
            width, height = im.size
        rows = [list(map(float, line.split())) for line in label.read_text().splitlines()]
        for values in rows:
            if len(values) != 5:
                raise ValueError(f"Invalid label: {label}")
            cls, x, y, w, h = values
            if cls != 0 or not (0 < w <= 1 and 0 < h <= 1 and w/2-1e-5 <= x <= 1-w/2+1e-5 and h/2-1e-5 <= y <= 1-h/2+1e-5):
                raise ValueError(f"Out-of-bounds label: {label}")
            counts[f"{split}_vertical" if h*height > w*width else f"{split}_horizontal"] += 1
        vertical = any(values[4]*height > values[3]*width for values in rows)
        repeats = max(1, args.vertical_repeat) if split == "train" and vertical else 1
        for repeat in range(repeats):
            stem = hashlib.sha256(f"{group}:{frame}:{repeat}".encode()).hexdigest()[:20]
            for kind, source, suffix in (("images", image, image.suffix), ("labels", label, ".txt")):
                target = args.output / kind / split / (stem+suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            counts[split] += 1
            manifest.append({"id": stem, "source_image": str(image), "source_label": str(label),
                             "video_group": group, "frame": frame, "origin": origin, "split": split,
                             "training_repeat": repeat})
    (args.output / "dataset.yaml").write_text(
        f"path: {args.output.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: watermark\n")
    report = {"counts": dict(counts), "video_groups": assignments, "samples": manifest,
              "limitations": ["Video-level split, not source-stream split", "No reviewed negatives", "Manual boxes screened on contact sheets, not pixel-perfect"]}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    main()
