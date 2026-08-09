"""Logging helpers for dataset building jobs."""
from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(directory: Path, level: str = "INFO") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(directory / "dataset_builder.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )

