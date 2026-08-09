"""Configuration loading and typed defaults."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import yaml

@dataclass
class DetectionConfig:
    roi_x1: float = .05; roi_y1: float = .05; roi_x2: float = .50; roi_y2: float = .25
    confidence_threshold: float = .80; padding: int = 4; samples: int = 16
    dynamic_samples_per_second: float = 16.0; max_dynamic_samples: int = 5000
    vertical_roi_x1: float = .05; vertical_roi_y1: float = .08
    vertical_roi_x2: float = .30; vertical_roi_y2: float = .55
@dataclass
class VideoConfig:
    output_codec: str = "libx264"; crf: int = 18; preset: str = "medium"
@dataclass
class ProcessingConfig:
    backend: str = "auto"; chunk_size: int = 50; use_gpu: bool = True; fp16: bool = True
@dataclass
class OutputConfig:
    preserve_audio: bool = True
@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

def load_config(path: Path) -> AppConfig:
    """Load YAML settings while retaining safe defaults for omitted keys."""
    if not path.exists(): return AppConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig(*(cls(**raw.get(name, {})) for name, cls in (("video", VideoConfig), ("detection", DetectionConfig), ("processing", ProcessingConfig), ("output", OutputConfig))))
