"""Production-oriented dataset builder orchestration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import logging
import time

import cv2

from .config import DatasetBuilderConfig
from .discovery import make_discovery_provider
from .duplicates import DuplicateFilter
from .labels import write_yolo_detection_label
from .image_io import write_image
from .logging_utils import configure_logging
from .metadata import sample_metadata
from .paths import DatasetPaths
from .preview import make_preview
from .reports import generate_report
from .roi import extract_sample
from .sampler import FrameSampler
from .scanner import discover_videos
from .state import DatasetState, VideoState


@dataclass(frozen=True)
class BuildResult:
    dataset_root: Path
    report: Path
    videos: int
    samples: int
    duplicates: int


class DatasetBuilder:
    def __init__(self, config: DatasetBuilderConfig):
        self.config = config
        self.paths = DatasetPaths.create(config.output.root)
        configure_logging(self.paths.logs, config.runtime.log_level)
        state_path = self.paths.cache / "state.json"
        if not config.runtime.resume and state_path.exists():
            state_path.unlink()
        self.state = DatasetState(self.paths.cache / "state.json")

    def run(self) -> BuildResult:
        videos = discover_videos(self.config.input)
        logging.info("Discovered %s video(s).", len(videos))
        start = time.perf_counter()
        duplicate_filter = DuplicateFilter(self.config.duplicates)
        selected = [
            video for video in videos
            if not (self.config.input.skip_processed and self.config.runtime.resume and self.state.is_done(video))
        ]
        if self.config.runtime.workers <= 1:
            for video in selected:
                self._process_video(video, duplicate_filter)
        else:
            with ThreadPoolExecutor(max_workers=self.config.runtime.workers) as pool:
                futures = {pool.submit(self._process_video, video, duplicate_filter): video for video in selected}
                for future in as_completed(futures):
                    future.result()
        self.state.save()
        report = generate_report(self.state.data, self.paths)
        logging.info("Finished dataset build in %.2fs. Report: %s", time.perf_counter() - start, report)
        return BuildResult(
            self.paths.root,
            report,
            len(videos),
            len(self.state.data.get("samples", [])),
            len(self.state.data.get("duplicates", [])),
        )

    def _process_video(self, video: Path, duplicate_filter: DuplicateFilter) -> None:
        logging.info("Processing video: %s", video)
        self.state.start_video(video)
        video_state = VideoState()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            self.state.fail_video(video, "OpenCV could not open video")
            logging.error("OpenCV could not open video: %s", video)
            return
        sampler = FrameSampler(self.config.sampling)
        discovery = make_discovery_provider(self.config.discovery)
        try:
            for frame_sample in sampler.samples(cap):
                video_state.frames_seen = frame_sample.frame_index + 1
                candidates = discovery.candidates(frame_sample.frame)
                if not candidates:
                    logging.debug("No candidates in %s frame %s", video.name, frame_sample.frame_index)
                    continue
                for order, candidate in enumerate(candidates):
                    sample_id = self._sample_id(video, frame_sample.frame_index, order)
                    extracted = extract_sample(
                        frame_sample.frame,
                        candidate,
                        self.config.output.roi_padding,
                        self.config.output.expanded_padding,
                    )
                    decision = duplicate_filter.check(sample_id, extracted.roi)
                    if decision.is_duplicate:
                        video_state.duplicates += 1
                        metadata = self._write_duplicate(sample_id, extracted.roi, video, frame_sample, candidate, decision)
                        self.state.add_duplicate(metadata)
                        logging.debug("Duplicate sample %s matched %s", sample_id, decision.matched_sample_id)
                        continue
                    files = self._write_sample(sample_id, frame_sample.frame, extracted, candidate)
                    metadata_path = self.paths.metadata / f"{sample_id}.json"
                    files["metadata"] = str(metadata_path)
                    metadata = sample_metadata(
                        sample_id,
                        video,
                        frame_sample,
                        frame_sample.frame.shape,
                        candidate,
                        extracted.box,
                        extracted.expanded_box,
                        files,
                    )
                    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    self.state.add_sample(metadata)
                    video_state.samples_saved += 1
                    logging.info("Saved sample %s from %s frame %s", sample_id, video.name, frame_sample.frame_index)
            self.state.finish_video(video, video_state)
        except Exception as exc:
            self.state.fail_video(video, str(exc))
            logging.exception("Dataset build failed for %s", video)
            raise
        finally:
            cap.release()

    def _write_sample(self, sample_id: str, frame, extracted, candidate) -> dict[str, str]:
        ext = self.config.output.image_format.lower().lstrip(".")
        params = [cv2.IMWRITE_JPEG_QUALITY, self.config.output.jpeg_quality] if ext in {"jpg", "jpeg"} else []
        files: dict[str, str] = {}
        if self.config.output.save_original_frames:
            path = self.paths.images / f"{sample_id}.{ext}"
            write_image(path, frame, params)
            files["original_frame"] = str(path)
        label_path = self.paths.labels / f"{sample_id}.txt"
        write_yolo_detection_label(label_path, candidate, frame.shape[1], frame.shape[0])
        files["label"] = str(label_path)
        roi_path = self.paths.roi / f"{sample_id}.{ext}"
        expanded_path = self.paths.expanded / f"{sample_id}.{ext}"
        write_image(roi_path, extracted.roi, params)
        write_image(expanded_path, extracted.expanded, params)
        files["roi"] = str(roi_path)
        files["expanded_crop"] = str(expanded_path)
        if self.config.output.save_masks:
            mask_path = self.paths.masks / f"{sample_id}.png"
            write_image(mask_path, extracted.mask)
            files["mask"] = str(mask_path)
        if self.config.output.save_previews:
            preview_path = self.paths.preview / f"{sample_id}.{ext}"
            write_image(preview_path, make_preview(frame, extracted.roi, candidate), params)
            files["preview"] = str(preview_path)
        return files

    def _write_duplicate(self, sample_id, roi, video, frame_sample, candidate, decision) -> dict:
        ext = self.config.output.image_format.lower().lstrip(".")
        path = self.paths.duplicates / f"{sample_id}.{ext}"
        write_image(path, roi)
        metadata_path = self.paths.metadata / f"{sample_id}.duplicate.json"
        return sample_metadata(
            sample_id,
            video,
            frame_sample,
            frame_sample.frame.shape,
            candidate,
            (candidate.x1, candidate.y1, candidate.x2, candidate.y2),
            (candidate.x1, candidate.y1, candidate.x2, candidate.y2),
            {"duplicate_roi": str(path), "metadata": str(metadata_path)},
            {
                "matched_sample_id": decision.matched_sample_id,
                "phash_distance": decision.phash_distance,
                "ssim": decision.ssim,
            },
        )

    @staticmethod
    def _sample_id(video: Path, frame_index: int, order: int) -> str:
        digest = hashlib.sha1(str(video.resolve()).encode("utf-8")).hexdigest()[:10]
        return f"{video.stem}_{digest}_f{frame_index:08d}_{order:02d}"
