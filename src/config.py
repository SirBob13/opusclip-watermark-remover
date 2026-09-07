"""Configuration loading and typed defaults."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import yaml

@dataclass
class DetectionConfig:
    model_path: str = ""; model_confidence: float = .6; model_imgsz: int = 640
    model_device: str = "cpu"
    roi_x1: float = .05; roi_y1: float = .05; roi_x2: float = .50; roi_y2: float = .25
    confidence_threshold: float = .80; padding: int = 4; samples: int = 16
    mask_value_threshold: int = 150; mask_saturation_threshold: int = 110
    mask_adaptive_offset: int = 18; mask_dilate_iterations: int = 2
    mask_close_kernel: int = 3; mask_channel_tolerance: int = 45
    auto_track_samples_per_second: float = 5.0; auto_track_max_samples: int = 1500
    auto_track_min_confidence: float = .82; auto_track_max_gap_seconds: float = 1.4
    auto_track_min_segment_seconds: float = .35
    auto_track_preroll_seconds: float = .35; auto_track_postroll_seconds: float = .35
    auto_track_intro_prediction: bool = True
    auto_track_intro_start_seconds: float = 4.0; auto_track_intro_max_detection_seconds: float = 6.0
    manual_keyframes: int = 15; manual_candidate_samples_per_second: float = 2.0
    manual_candidate_confidence: float = .55; manual_max_candidate_frames: int = 12
    dynamic_samples_per_second: float = 24.0; max_dynamic_samples: int = 7000
    vertical_roi_x1: float = .02; vertical_roi_y1: float = .00
    vertical_roi_x2: float = .50; vertical_roi_y2: float = .60
    initial_detection_frames: int = 120
@dataclass
class TrackingConfig:
    enabled: bool = True; prediction_enabled: bool = True; velocity_smoothing: float = .7
    max_velocity_x: float = .05; max_velocity_y: float = .05
    local_search_margin_x: float = .08; local_search_margin_y: float = .08
    expanded_search_margin_x: float = .15; expanded_search_margin_y: float = .15
    max_lost_frames: int = 10; recovery_enabled: bool = True; full_redetection_enabled: bool = True
    position_weight: float = .30; appearance_weight: float = .25; detection_weight: float = .45
    min_association_score: float = .45; debug_interval_frames: int = 100
@dataclass
class VideoConfig:
    output_codec: str = "auto"; crf: int = 18; preset: str = "medium"
@dataclass
class ProcessingConfig:
    lossless_intermediates: bool = False
    lama_model_path: str = "models/big-lama.pt"
    lama_device: str = "auto"; lama_context: int = 96; lama_max_size: int = 512
    backend: str = "auto"; chunk_size: int = 50; use_gpu: bool = True; fp16: bool = True
    inpaint_radius: int = 5; feather_edges: bool = True; feather_kernel: int = 9
@dataclass
class OutputConfig:
    preserve_audio: bool = True
@dataclass
class DatasetCaptureConfig:
    enabled: bool = True
    save_manual_frames: bool = True
    output_dir: str = "dataset"
    split: str = "review"
@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    dataset_capture: DatasetCaptureConfig = field(default_factory=DatasetCaptureConfig)

def load_config(path: Path) -> AppConfig:
    """Load YAML settings while retaining safe defaults for omitted keys."""
    if not path.exists(): return AppConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig(*(cls(**raw.get(name, {})) for name, cls in (("video", VideoConfig), ("detection", DetectionConfig), ("tracking", TrackingConfig), ("processing", ProcessingConfig), ("output", OutputConfig), ("dataset_capture", DatasetCaptureConfig))))
