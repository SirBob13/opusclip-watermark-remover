"""Local OpusClip watermark remover entry point."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from src.config import AppConfig, load_config
from src.gui import launch_gui
from src.utils import AppError, application_root, configure_logging, choose_video, confirm
from src.video_processor import VideoProcessor


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Remove an OpusClip watermark locally using video inpainting.")
    p.add_argument("--input", type=Path, help="MP4/MOV input video")
    p.add_argument("--batch-manual", nargs="+", type=Path, help="Process multiple videos sequentially with manual selection")
    p.add_argument("--output", type=Path, help="Destination MP4 (default: output/<name>_cleaned.mp4)")
    p.add_argument("--manual", action="store_true", help="Select one or more watermark regions across time-spaced keyframes")
    p.add_argument("--model", type=Path, help="Local YOLO watermark detection weights")
    p.add_argument("--device", default=None, help="YOLO device: cpu or CUDA index such as 0")
    p.add_argument("--backend", choices=("auto", "opencv", "lama", "propainter"), default=None)
    p.add_argument("--lossless-intermediates", action="store_true", help="Use lossless FFV1 chunks before final encoding; needs more temporary disk space")
    p.add_argument("--test-detection", action="store_true", help="Save detection diagnostic images only")
    p.add_argument("--benchmark", action="store_true", help="Process a short benchmark sample")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted job instead of starting a fresh processing pass")
    p.add_argument("--progress-file", type=Path, help="Write machine-readable processing progress to this JSON file")
    p.add_argument("--gui", action="store_true", help="Open the simple Tkinter interface")
    p.add_argument("--yes", action="store_true", help="Accept detected mask without an interactive confirmation")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    return p


def main() -> int:
    root = application_root()
    os.chdir(root)
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:
        sys.argv.extend([
            "--gui", "--model", str(root / "models" / "opusclip_yolo11n.pt"),
            "--device", "0", "--backend", "lama", "--lossless-intermediates",
        ])
    args = parser().parse_args()
    if args.gui:
        launch_gui(config_path=args.config.resolve(), model_path=args.model.resolve() if args.model else None, device=args.device, backend=args.backend, lossless=args.lossless_intermediates)
        return 0
    configure_logging()
    cfg: AppConfig = load_config(args.config)
    if args.model:
        cfg.detection.model_path = str(args.model)
    if args.device is not None:
        cfg.detection.model_device = args.device
    if args.backend:
        cfg.processing.backend = args.backend
    if args.lossless_intermediates:
        cfg.processing.lossless_intermediates = True
    if args.batch_manual:
        from src.batch import process_manual_batch
        process_manual_batch(args.batch_manual, cfg, args.yes, args.output, progress_path=args.progress_file)
        return 0
    video = args.input or choose_video()
    if not video:
        print("No video selected.")
        return 2
    try:
        processor = VideoProcessor(video, args.output, cfg)
        if args.test_detection:
            result = processor.test_detection(manual=args.manual)
            print(result.summary())
            return 0
        if args.benchmark:
            processor.benchmark(manual=args.manual)
            return 0
        detection = processor.detect(manual=args.manual, progress_path=args.progress_file)
        print(detection.summary())
        processor.write_preview(detection)
        if not args.yes and not args.manual and not confirm("Mask looks correct? [Y/n] ", default=True):
            detection = processor.detect(manual=True)
        output = processor.process(detection, resume=args.resume, progress_path=args.progress_file)
        print(f"\nDone!\nOutput: {output}")
        return 0
    except AppError as exc:
        logging.error("%s", exc)
        print(f"\nERROR:\n{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume the checkpoint.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
