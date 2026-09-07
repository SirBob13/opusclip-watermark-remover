"""Train an OpusClip watermark detector with Ultralytics YOLO."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="Train a YOLO watermark detector.")
    command.add_argument("--data", type=Path, default=Path("yolo_opus_ai/dataset.yaml"))
    command.add_argument("--model", default="yolo11n.pt", help="Pretrained Ultralytics model")
    command.add_argument("--epochs", type=int, default=100)
    command.add_argument("--imgsz", type=int, default=960)
    command.add_argument("--batch", type=int, default=-1, help="Batch size; -1 enables auto batch")
    command.add_argument("--device", default="0", help="CUDA device, cpu, or mps")
    command.add_argument("--workers", type=int, default=2)
    command.add_argument("--project", type=Path, default=Path("runs/watermark"))
    command.add_argument("--name", default="yolo11n_opusclip")
    command.add_argument("--patience", type=int, default=20)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                         help="Mixed precision; disabled by default for GTX 16-series stability")
    return command


def main() -> int:
    args = parser().parse_args()
    if not args.data.exists():
        raise SystemExit(f"Dataset YAML was not found: {args.data}")
    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        patience=args.patience,
        pretrained=True,
        cache=False,
        plots=True,
        seed=args.seed,
        amp=args.amp,
        fliplr=0.0,
        flipud=0.0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
