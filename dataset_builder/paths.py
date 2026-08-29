"""Dataset directory layout."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetPaths:
    root: Path
    images: Path
    labels: Path
    roi: Path
    expanded: Path
    masks: Path
    metadata: Path
    preview: Path
    reports: Path
    csv: Path
    duplicates: Path
    rejected: Path
    cache: Path
    logs: Path

    @classmethod
    def create(cls, root: Path) -> "DatasetPaths":
        paths = cls(
            root=root,
            images=root / "images",
            labels=root / "labels",
            roi=root / "roi",
            expanded=root / "expanded",
            masks=root / "masks",
            metadata=root / "metadata",
            preview=root / "preview",
            reports=root / "reports",
            csv=root / "csv",
            duplicates=root / "duplicates",
            rejected=root / "rejected",
            cache=root / "cache",
            logs=root / "logs",
        )
        for path in paths.__dict__.values():
            path.mkdir(parents=True, exist_ok=True)
        return paths
