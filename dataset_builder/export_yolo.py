"""Export collected watermark samples into a YOLO training layout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExportResult:
    output: Path
    train: int
    val: int
    test: int
    skipped: int


def export_yolo(
    dataset_root: Path,
    output: Path,
    train_ratio: float = 0.80,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05,
    class_names: tuple[str, ...] = ("watermark",),
) -> ExportResult:
    """Create a video-grouped YOLO detection split from a Dataset Builder root."""
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    rows = _read_index(dataset_root)
    split_by_video = _assign_video_splits(rows, train_ratio, val_ratio, test_ratio)
    output.mkdir(parents=True, exist_ok=True)
    _reset_export_layout(output)
    counts = {"train": 0, "val": 0, "test": 0}
    skipped = 0
    for row in rows:
        image = _resolve_index_path(dataset_root, row.get("image_path", ""))
        label = _resolve_index_path(dataset_root, row.get("label_path", ""))
        if not image.exists() or not label.exists():
            skipped += 1
            continue
        video_name = row.get("video_name") or image.stem
        split = split_by_video[video_name]
        image_dest = output / "images" / split / image.name
        label_dest = output / "labels" / split / label.name
        image_dest.parent.mkdir(parents=True, exist_ok=True)
        label_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_dest)
        shutil.copy2(label, label_dest)
        counts[split] += 1
    _write_dataset_yaml(output, class_names)
    _write_export_report(output, dataset_root, counts, skipped, class_names, split_by_video)
    return ExportResult(output, counts["train"], counts["val"], counts["test"], skipped)


def _reset_export_layout(output: Path) -> None:
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            path = output / kind / split
            if path.exists():
                shutil.rmtree(path)


def _read_index(dataset_root: Path) -> list[dict[str, str]]:
    index = dataset_root / "csv" / "dataset_index.csv"
    if not index.exists():
        raise FileNotFoundError(f"Dataset index not found: {index}")
    with index.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    if any(value < 0 for value in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Split ratios cannot be negative")
    if train_ratio + val_ratio + test_ratio <= 0:
        raise ValueError("Split ratios must sum to a positive value")


def _assign_video_splits(
    rows: list[dict[str, str]], train_ratio: float, val_ratio: float, test_ratio: float
) -> dict[str, str]:
    """Assign whole videos to splits while keeping small datasets usable."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        name = row.get("video_name") or Path(row.get("image_path", "")).stem
        grouped[name].append(row)
    videos = sorted(grouped, key=lambda name: hashlib.sha1(name.encode("utf-8")).hexdigest())
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    active = [name for name, ratio in ratios.items() if ratio > 0]
    assignments: dict[str, str] = {}
    split_counts = {name: 0 for name in active}
    total_samples = sum(len(items) for items in grouped.values())

    # Seed requested splits when enough independent videos exist.
    for split, video in zip(active, videos):
        assignments[video] = split
        split_counts[split] += len(grouped[video])

    total_ratio = sum(ratios.values())
    targets = {name: total_samples * ratios[name] / total_ratio for name in active}
    for video in videos[len(active):]:
        split = max(active, key=lambda name: targets[name] - split_counts[name])
        assignments[video] = split
        split_counts[split] += len(grouped[video])
    return assignments


def _resolve_index_path(dataset_root: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or path.exists():
        return path
    candidate = dataset_root.parent / path
    return candidate if candidate.exists() else path


def _write_dataset_yaml(output: Path, class_names: tuple[str, ...]) -> None:
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(class_names))
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )


def _write_export_report(
    output: Path,
    dataset_root: Path,
    counts: dict[str, int],
    skipped: int,
    class_names: tuple[str, ...],
    split_by_video: dict[str, str],
) -> None:
    report = {
        "source_dataset": str(dataset_root.resolve()),
        "output": str(output.resolve()),
        "format": "YOLO Detection",
        "classes": list(class_names),
        "splits": counts,
        "total_exported": sum(counts.values()),
        "skipped_missing_files": skipped,
        "video_splits": split_by_video,
    }
    (output / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="Export a Dataset Builder dataset to YOLO train/val/test folders.")
    command.add_argument("dataset", type=Path, help="Dataset Builder output root")
    command.add_argument("--output", type=Path, default=Path("yolo_dataset"), help="YOLO dataset output directory")
    command.add_argument("--train", type=float, default=0.80, help="Train split ratio")
    command.add_argument("--val", type=float, default=0.15, help="Validation split ratio")
    command.add_argument("--test", type=float, default=0.05, help="Test split ratio")
    return command


def main() -> int:
    args = parser().parse_args()
    result = export_yolo(args.dataset, args.output, args.train, args.val, args.test)
    print(f"YOLO dataset: {result.output}")
    print(f"Train: {result.train}")
    print(f"Val: {result.val}")
    print(f"Test: {result.test}")
    print(f"Skipped: {result.skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
