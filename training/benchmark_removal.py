"""Measure local inpainting on real labeled frames and save ROI comparisons."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.config import load_config
from src.detector import Detection
from src.inpainting import select_backend
from src.mask_generator import make_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("yolo_opus_combined"))
    parser.add_argument("--output", type=Path, default=Path("output/ai_review/removal"))
    parser.add_argument("--backend", choices=("opencv", "lama"), default="opencv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path("config.yaml"))
    cfg.processing.feather_edges = False
    backend = select_backend(args.backend, cfg.processing)
    counts, results = {"horizontal": 0, "vertical": 0}, []
    for path in sorted((args.dataset / "images/val").glob("*.jpg")):
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        values = (args.dataset / "labels/val" / (path.stem+".txt")).read_text().splitlines()
        if len(values) != 1:
            continue
        _, cx, cy, bw, bh = map(float, values[0].split())
        layout = "vertical" if bh*h > bw*w else "horizontal"
        if counts[layout] >= 3:
            continue
        box = Detection(round((cx-bw/2)*w), round((cy-bh/2)*h), round((cx+bw/2)*w), round((cy+bh/2)*h), 1)
        mask = make_mask(frame, box, cfg.detection)
        elapsed = {}
        for name, call in (("full_frame_telea", lambda: cv2.inpaint(frame, mask, cfg.processing.inpaint_radius, cv2.INPAINT_TELEA)),
                           (f"cropped_{args.backend}", lambda: backend.inpaint(frame, mask))):
            call()
            start = perf_counter()
            repetitions = 1 if args.backend == "lama" else 5
            for _ in range(repetitions):
                result = call()
            elapsed[name] = (perf_counter()-start)/repetitions
        unchanged = bool(np.array_equal(frame[mask == 0], result[mask == 0]))
        x1,y1,x2,y2 = max(0,box.x1-25),max(0,box.y1-25),min(w,box.x2+25),min(h,box.y2+25)
        overlay = frame.copy()
        overlay[mask > 0] = (0, 0, 255)
        tiles = [im[y1:y2,x1:x2] for im in (frame, overlay, result)]
        preview = np.concatenate(tiles, axis=1)
        cv2.imencode(".png", preview)[1].tofile(args.output / f"{layout}_{counts[layout]}.png")
        results.append({"image": str(path), "layout": layout, "seconds": elapsed,
                        "unmasked_pixels_unchanged": unchanged, "masked_pixels": int(np.count_nonzero(mask))})
        counts[layout] += 1
    (args.output / "benchmark.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
