"""Input video discovery."""
from __future__ import annotations

from pathlib import Path

from .config import InputConfig


def discover_videos(config: InputConfig) -> list[Path]:
    videos: list[Path] = []
    seen: set[Path] = set()
    extensions = {item.lower() for item in config.extensions}
    for path in config.paths:
        resolved = path.expanduser()
        if resolved.is_file() and resolved.suffix.lower() in extensions:
            _append(videos, seen, resolved)
        elif resolved.is_dir():
            iterator = resolved.rglob("*") if config.recursive else resolved.glob("*")
            for item in iterator:
                if item.is_file() and item.suffix.lower() in extensions:
                    _append(videos, seen, item)
    return videos


def _append(videos: list[Path], seen: set[Path], path: Path) -> None:
    resolved = path.resolve()
    if resolved not in seen:
        seen.add(resolved)
        videos.append(resolved)

