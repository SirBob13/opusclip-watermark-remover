"""Configuration for the dataset builder subsystem."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json

import yaml


@dataclass
class InputConfig:
    paths: list[Path] = field(default_factory=list)
    recursive: bool = True
    extensions: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".avi", ".webm")
    skip_processed: bool = True


@dataclass
class SamplingConfig:
    strategy: str = "fps"
    every_n_frames: int = 30
    every_seconds: float = 1.0
    fps: float = 1.0
    scene_threshold: float = 0.30
    motion_threshold: float = 0.035
    min_frame_gap: int = 8
    max_frames_per_video: int = 800
    adaptive_min_confidence: float = 0.35


@dataclass
class DiscoveryConfig:
    model_path: Path | None = None
    model_device: str = "cpu"
    model_confidence: float = 0.15
    model_orientations: tuple[str, ...] = ("horizontal", "vertical")
    model_roi_x1: float = 0.0
    model_roi_y1: float = 0.0
    model_roi_x2: float = 1.0
    model_roi_y2: float = 1.0
    model_min_vertical_aspect: float = 1.0
    use_existing_detector: bool = True
    scan_full_frame: bool = True
    grid_rows: int = 3
    grid_cols: int = 3
    min_confidence: float = 0.70
    max_candidates_per_frame: int = 1
    bright_value_threshold: int = 135
    saturation_threshold: int = 165
    template_matching_enabled: bool = True
    horizontal_template: Path = Path("assets/opusclip_template_current.png")
    vertical_template: Path = Path("assets/opusclip_vertical_template.png")
    template_match_threshold: float = 0.50
    min_template_score: float = 0.18
    min_logo_component_score: float = 0.18
    non_template_min_similarity: float = 0.32
    non_template_min_logo_score: float = 0.55
    max_relative_area: float = 0.08
    min_relative_area: float = 0.00008
    min_horizontal_width_ratio: float = 0.13
    min_horizontal_height_ratio: float = 0.022
    max_subtitle_band_overlap: float = 0.40
    template_weight: float = 0.45
    geometry_weight: float = 0.20
    appearance_weight: float = 0.20
    position_weight: float = 0.10
    temporal_weight: float = 0.05


@dataclass
class OutputConfig:
    root: Path = Path("dataset")
    image_format: str = "jpg"
    jpeg_quality: int = 94
    roi_padding: int = 10
    expanded_padding: int = 32
    save_original_frames: bool = True
    save_masks: bool = True
    save_previews: bool = True


@dataclass
class DuplicateConfig:
    enabled: bool = True
    phash_threshold: int = 8
    ssim_threshold: float = 0.94
    compare_size: int = 128


@dataclass
class RuntimeConfig:
    workers: int = 1
    resume: bool = True
    log_level: str = "INFO"


@dataclass
class DatasetBuilderConfig:
    input: InputConfig = field(default_factory=InputConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    duplicates: DuplicateConfig = field(default_factory=DuplicateConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DatasetBuilderConfig":
        return cls(
            input=_make(InputConfig, raw.get("input", {})),
            sampling=_make(SamplingConfig, raw.get("sampling", {})),
            discovery=_make(DiscoveryConfig, raw.get("discovery", {})),
            output=_make(OutputConfig, raw.get("output", {})),
            duplicates=_make(DuplicateConfig, raw.get("duplicates", {})),
            runtime=_make(RuntimeConfig, raw.get("runtime", {})),
        )


def _make(model: type, values: dict[str, Any]) -> Any:
    fields = getattr(model, "__dataclass_fields__")
    prepared = {}
    for key, value in values.items():
        if key not in fields:
            continue
        if key in {"paths"}:
            prepared[key] = [Path(item) for item in value]
        elif key in {"root"}:
            prepared[key] = Path(value)
        elif key in {"horizontal_template", "vertical_template", "model_path"}:
            prepared[key] = Path(value) if value else None
        elif key == "extensions":
            prepared[key] = tuple(str(item).lower() for item in value)
        elif key == "model_orientations":
            prepared[key] = tuple(str(item).lower() for item in value)
        else:
            prepared[key] = value
    return model(**prepared)


def load_config(path: Path | None = None) -> DatasetBuilderConfig:
    if path is None or not path.exists():
        return DatasetBuilderConfig()
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return DatasetBuilderConfig.from_dict(raw)
