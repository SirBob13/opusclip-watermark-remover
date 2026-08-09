"""Checkpoint and resume state."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any
import json
import time


@dataclass
class VideoState:
    status: str = "pending"
    frames_seen: int = 0
    samples_saved: int = 0
    duplicates: int = 0
    updated_at: float = field(default_factory=time.time)


class DatasetState:
    def __init__(self, path: Path):
        self.path = path
        self._lock = Lock()
        self.data: dict[str, Any] = {"videos": {}, "samples": [], "duplicates": []}
        if path.exists():
            self.data.update(json.loads(path.read_text(encoding="utf-8")))

    def is_done(self, video: Path) -> bool:
        with self._lock:
            item = self.data["videos"].get(str(video.resolve()))
            return bool(item and item.get("status") == "done")

    def start_video(self, video: Path) -> None:
        with self._lock:
            key = str(video.resolve())
            current = self.data["videos"].get(key, {})
            current.update({"status": "running", "updated_at": time.time()})
            self.data["videos"][key] = current
            self._save_unlocked()

    def finish_video(self, video: Path, state: VideoState) -> None:
        with self._lock:
            state.status = "done"
            state.updated_at = time.time()
            self.data["videos"][str(video.resolve())] = state.__dict__
            self._save_unlocked()

    def fail_video(self, video: Path, error: str) -> None:
        with self._lock:
            key = str(video.resolve())
            current = self.data["videos"].get(key, {})
            current.update({"status": "failed", "error": error, "updated_at": time.time()})
            self.data["videos"][key] = current
            self._save_unlocked()

    def add_sample(self, metadata: dict[str, Any]) -> None:
        with self._lock:
            self.data["samples"].append(metadata)

    def add_duplicate(self, metadata: dict[str, Any]) -> None:
        with self._lock:
            self.data["duplicates"].append(metadata)

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
