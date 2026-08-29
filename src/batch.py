"""Sequential manual-selection batch orchestration for dataset capture."""
from __future__ import annotations
import json, logging
from pathlib import Path
from typing import Callable
from .config import AppConfig
from .video_processor import VideoProcessor
from .utils import AppError

def _sample_count(config: AppConfig) -> int:
    path = Path(config.dataset_capture.output_dir) / "metadata.jsonl"
    if not path.exists(): return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

def _write_batch_progress(path: Path | None, number: int, total: int, message: str) -> None:
    if not path:
        return
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({"stage":"batch","current":number,"total":max(1,total),"percent":round(number*100/max(1,total),2),"message":message}),encoding="utf-8")
    except OSError:
        logging.debug("Could not write batch progress file: %s", path)

def process_manual_batch(videos: list[Path], config: AppConfig, yes: bool = False, output: Path | None = None, processor_factory: Callable[..., VideoProcessor] = VideoProcessor, progress_path: Path | None = None) -> dict[str, object]:
    successful: list[Path] = []; failed: list[tuple[Path, str]] = []; before = _sample_count(config)
    total = len(videos)
    for number, video in enumerate(videos, 1):
        print(f"\nProcessing video {number} / {total}\nCurrent video: {video.name}")
        _write_batch_progress(progress_path, number-1, total, f"Selecting watermark for {video.name}")
        processor = None
        try:
            # Batch outputs use each source stem; a single explicit output
            # would otherwise overwrite every earlier video's result.
            processor = processor_factory(video, None, config)
            detection = processor.detect(manual=True)
            processor.write_preview(detection)
            _write_batch_progress(progress_path, number-1, total, f"Rendering {video.name}")
            processor.process(detection, progress_path=progress_path)
            successful.append(video)
        except Exception as exc:  # isolate one bad video from the remaining batch
            failed.append((video, str(exc)))
            logging.exception("Batch video failed: %s", video)
        finally:
            if processor is not None and getattr(processor, "cap", None) is not None:
                processor.cap.release()
        _write_batch_progress(progress_path, number, total, f"Finished {number}/{total} videos")
    added = max(0, _sample_count(config) - before)
    print(f"\nVideos processed: {total}\nSuccessful: {len(successful)}\nFailed: {len(failed)}\nDataset samples added: {added}")
    return {"successful": successful, "failed": failed, "samples_added": added}
