"""Compare classical and YOLO boxes at operational thresholds on a fixed split."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.detector import Detection, WatermarkDetector
from src.yolo_detector import YoloDetector


def iou(a, b):
    intersection = max(0, min(a.x2,b.x2)-max(a.x1,b.x1))*max(0,min(a.y2,b.y2)-max(a.y1,b.y1))
    union = (a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-intersection
    return intersection/max(union, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("yolo_opus_combined"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, default=Path("output/ai_review/detectors"))
    args = parser.parse_args()
    cfg = load_config(Path("config.yaml"))
    cfg.detection.model_path, cfg.detection.model_device = str(args.model), args.device
    detectors = {"classical": WatermarkDetector(cfg.detection), "yolo": YoloDetector(cfg.detection)}
    args.output.mkdir(parents=True, exist_ok=True)
    totals = {name: {"tp": 0, "fp": 0, "fn": 0, "seconds": 0, "vertical_tp": 0, "vertical_gt": 0} for name in detectors}
    samples = []
    files = sorted((args.dataset / "images" / args.split).glob("*.jpg"))
    for path in files:
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        h,w = frame.shape[:2]
        gt = []
        for line in (args.dataset / "labels" / args.split / (path.stem+".txt")).read_text().splitlines():
            _,x,y,bw,bh = map(float,line.split())
            gt.append(Detection((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h,1))
        sample = {"image": str(path)}
        previews = []
        for name, detector in detectors.items():
            start = perf_counter()
            candidates = detector.candidates(frame)
            threshold = cfg.detection.auto_track_min_confidence if name == "classical" else cfg.detection.model_confidence
            # The current timeline consumes the highest-confidence candidate only.
            candidates = candidates[:1] if candidates and candidates[0].confidence >= threshold else []
            totals[name]["seconds"] += perf_counter()-start
            unmatched = set(range(len(gt)))
            matched = []
            for box in candidates:
                index = max(unmatched, key=lambda i: iou(box,gt[i]), default=None)
                if index is not None and iou(box,gt[index]) >= .5:
                    unmatched.remove(index)
                    matched.append(index)
                else:
                    totals[name]["fp"] += 1
            totals[name]["tp"] += len(matched)
            totals[name]["fn"] += len(unmatched)
            vertical = {i for i,b in enumerate(gt) if b.y2-b.y1 > b.x2-b.x1}
            totals[name]["vertical_gt"] += len(vertical)
            totals[name]["vertical_tp"] += len(vertical.intersection(matched))
            sample[name] = {"tp": len(matched), "fn": len(unmatched), "boxes": [vars(b) for b in candidates]}
            preview = frame.copy()
            for b in gt:
                cv2.rectangle(preview,(int(b.x1),int(b.y1)),(int(b.x2),int(b.y2)),(0,255,0),3)
            for b in candidates:
                cv2.rectangle(preview,(b.x1,b.y1),(b.x2,b.y2),(0,0,255),3)
            previews.append(cv2.resize(preview, (270,480)))
        if len(samples) < 12 or sample["yolo"]["fn"]:
            cv2.imencode(".jpg",np.concatenate(previews,axis=1))[1].tofile(args.output/(path.stem+".jpg"))
        samples.append(sample)
    for stats in totals.values():
        stats["precision"] = stats["tp"]/max(1,stats["tp"]+stats["fp"])
        stats["recall"] = stats["tp"]/max(1,stats["tp"]+stats["fn"])
    report = {"split": args.split, "images": len(files), "iou_threshold": .5, "totals": totals, "samples": samples}
    (args.output/"comparison.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(totals,indent=2))


if __name__ == "__main__":
    main()
