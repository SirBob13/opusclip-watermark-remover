"""Evaluate saved weights without touching the held-out split during training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("yolo_opus_ai/dataset.yaml"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=Path("runs/watermark/evaluation"))
    args = parser.parse_args()
    model = YOLO(str(args.model))
    report = {"weights": str(args.model.resolve()), "data": str(args.data.resolve()),
              "warning": "Small mixed manual/pseudo-labeled dataset. Video-level splits may share source streams; metrics do not establish generalization to new streams or watermark-free footage.",
              "splits": {}}
    for split in ("val", "test"):
        result = model.val(data=str(args.data.resolve()), split=split, device=args.device,
                           imgsz=args.imgsz, batch=4, workers=0, half=False,
                           project=str(args.output.resolve()), name=split, plots=True)
        report["splits"][split] = {key: float(value) for key, value in result.results_dict.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
