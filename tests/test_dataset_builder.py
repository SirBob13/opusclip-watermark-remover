from pathlib import Path

import cv2
import numpy as np

from dataset_builder.config import DatasetBuilderConfig
from dataset_builder.discovery import BrightTextProvider, WatermarkCandidate, _dedupe_candidates, make_discovery_provider
from dataset_builder.duplicates import DuplicateFilter
from dataset_builder.export_yolo import _assign_video_splits
from dataset_builder.labels import validate_yolo_label, write_yolo_detection_label
from dataset_builder.image_io import write_image
from dataset_builder.roi import extract_sample
from dataset_builder.sampler import FrameSampler
from dataset_builder.scanner import discover_videos


def test_scanner_finds_nested_videos(tmp_path):
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    video = nested / "clip.mp4"
    video.write_bytes(b"not a real video")
    config = DatasetBuilderConfig().input
    config.paths = [tmp_path]
    found = discover_videos(config)
    assert found == [video.resolve()]


def test_bright_text_provider_finds_watermark_like_region():
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[40:55, 80:210] = 255
    config = DatasetBuilderConfig().discovery
    provider = BrightTextProvider(config)
    candidates = provider.candidates(frame)
    assert candidates
    assert candidates[0].orientation == "horizontal"


def test_opusclip_discovery_accepts_template_like_logo():
    frame = np.zeros((360, 640, 3), np.uint8)
    template = cv2.imread("assets/opusclip_template_current.png", cv2.IMREAD_GRAYSCALE)
    assert template is not None
    logo = cv2.resize(template, (144, 34), interpolation=cv2.INTER_AREA)
    frame[24:58, 24:168] = cv2.cvtColor(logo, cv2.COLOR_GRAY2BGR)
    config = DatasetBuilderConfig().discovery
    config.min_confidence = 0.45
    provider = make_discovery_provider(config)
    candidates = provider.candidates(frame)
    assert candidates
    assert candidates[0].orientation == "horizontal"
    assert candidates[0].x1 <= 30 and candidates[0].y1 <= 30


def test_opusclip_discovery_rejects_plain_subtitle_text():
    frame = np.zeros((360, 640, 3), np.uint8)
    cv2.putText(frame, "THIS IS JUST A SUBTITLE", (80, 285), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    config = DatasetBuilderConfig().discovery
    config.min_confidence = 0.45
    provider = make_discovery_provider(config)
    assert provider.candidates(frame) == []


def test_roi_extraction_returns_crop_and_mask():
    frame = np.zeros((160, 200, 3), np.uint8)
    frame[30:45, 20:120] = 255
    candidate = BrightTextProvider(DatasetBuilderConfig().discovery).candidates(frame)[0]
    sample = extract_sample(frame, candidate, 4, 12)
    assert sample.roi.size
    assert sample.expanded.shape[0] >= sample.roi.shape[0]
    assert sample.mask.max() > 0


def test_yolo_label_is_training_ready(tmp_path):
    frame = np.zeros((160, 200, 3), np.uint8)
    frame[30:45, 20:120] = 255
    candidate = BrightTextProvider(DatasetBuilderConfig().discovery).candidates(frame)[0]
    label = tmp_path / "sample.txt"
    write_yolo_detection_label(label, candidate, 200, 160)
    assert validate_yolo_label(label, "sample") == []
    parts = label.read_text(encoding="utf-8").split()
    assert parts[0] == "0"
    assert all(0.0 <= float(value) <= 1.0 for value in parts[1:])


def test_duplicate_filter_combines_phash_and_ssim():
    config = DatasetBuilderConfig().duplicates
    duplicate_filter = DuplicateFilter(config)
    image = np.zeros((64, 128, 3), np.uint8)
    image[:, 20:90] = 255
    assert not duplicate_filter.check("a", image).is_duplicate
    assert duplicate_filter.check("b", image.copy()).is_duplicate


def test_frame_sampler_fps_strategy(tmp_path):
    video = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for index in range(20):
        writer.write(np.full((64, 64, 3), index, np.uint8))
    writer.release()
    cap = cv2.VideoCapture(str(video))
    config = DatasetBuilderConfig().sampling
    config.strategy = "fps"
    config.fps = 2
    config.min_frame_gap = 1
    samples = list(FrameSampler(config).samples(cap))
    cap.release()
    assert [sample.frame_index for sample in samples[:3]] == [0, 5, 10]


def test_yolo_split_keeps_each_video_in_one_split():
    rows = [
        {"video_name": video, "image_path": f"{video}_{index}.jpg"}
        for video in ("one.mp4", "two.mp4", "three.mp4", "four.mp4")
        for index in range(4)
    ]
    assignments = _assign_video_splits(rows, 0.8, 0.1, 0.1)
    assert set(assignments) == {"one.mp4", "two.mp4", "three.mp4", "four.mp4"}
    assert set(assignments.values()) == {"train", "val", "test"}


def test_candidate_dedupe_suppresses_contained_partial_box():
    full = WatermarkCandidate(100, 100, 400, 180, 0.9, "horizontal", "test")
    partial = WatermarkCandidate(210, 110, 390, 175, 0.8, "horizontal", "test")
    separate = WatermarkCandidate(700, 500, 950, 580, 0.7, "horizontal", "test")
    assert _dedupe_candidates([partial, separate, full], 0.0, 3) == [full, separate]


def test_image_writer_supports_unicode_paths(tmp_path):
    output = tmp_path / "sample_😂.png"
    write_image(output, np.full((12, 18, 3), 127, np.uint8))
    loaded = cv2.imdecode(np.fromfile(output, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert loaded.shape == (12, 18, 3)
