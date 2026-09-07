"""Render a short real-video sample using previously captured manual annotations."""
import argparse
import json
from pathlib import Path
import subprocess

from src.config import load_config
from src.detector import Detection
from src.ffmpeg_utils import require_ffmpeg
from src.tracker import DetectionTrack
from src.video_processor import VideoProcessor
from training.prepare_combined import video_group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--start", type=float, default=4)
    parser.add_argument("--duration", type=float, default=6)
    parser.add_argument("--backend", choices=("opencv", "lama"), default="lama")
    parser.add_argument("--output", type=Path, default=Path("output/ai_review/manual_video"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.output / "manual_review_source.mkv"
    if source.exists():
        raise SystemExit("Choose a new --output directory; source sample already exists.")
    cfg = load_config(Path("config.yaml"))
    cfg.dataset_capture.enabled = False
    cfg.processing.backend = args.backend
    cfg.processing.lossless_intermediates = True
    subprocess.run([require_ffmpeg(), "-v", "error", "-n", "-ss", str(args.start), "-i", str(args.input),
                    "-t", str(args.duration), "-map", "0:v:0", "-map", "0:a?", "-c:v", "ffv1",
                    "-c:a", "pcm_s16le", str(source)], check=True)
    processor = VideoProcessor(source, args.output / f"manual_{args.backend}.mp4", cfg)
    try:
        keyframes = {}
        for line in Path("dataset/metadata.jsonl").read_text().splitlines():
            row = json.loads(line)
            if video_group(row["source_video"]) != video_group(args.input.name):
                continue
            x,y,w,h = row["bbox_normalized"]
            box = Detection(round((x-w/2)*processor.width),round((y-h/2)*processor.height),
                            round((x+w/2)*processor.width),round((y+h/2)*processor.height),1)
            index = round((row["frame_time_seconds"]-args.start)*processor.fps)
            keyframes[index] = [box]
        if not keyframes:
            raise SystemExit("No saved manual labels match this source video.")
        original = DetectionTrack(sorted(keyframes.items()))
        last = max(0, processor.frames-1)
        selected = {i:b for i,b in keyframes.items() if 0 < i < last}
        selected[0], selected[last] = original.boxes_at(0), original.boxes_at(last)
        track = DetectionTrack(sorted(selected.items()))
        processor.write_preview(track)
        processor.process(track, progress_path=args.output / "progress.json")
    finally:
        processor.cap.release()


if __name__ == "__main__":
    main()
