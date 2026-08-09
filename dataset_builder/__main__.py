"""Command line interface for the dataset builder."""
from __future__ import annotations

import argparse
from pathlib import Path

from .builder import DatasetBuilder
from .config import load_config


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build watermark detection datasets from videos.")
    p.add_argument("inputs", nargs="*", type=Path, help="Video files or folders to scan")
    p.add_argument("--config", type=Path, help="Dataset builder YAML/JSON config")
    p.add_argument("--output", type=Path, help="Dataset output directory")
    p.add_argument("--strategy", choices=("every_n_frames", "every_seconds", "fps", "scene_change", "motion", "adaptive"))
    p.add_argument("--recursive", action="store_true", default=None, help="Recursively scan input folders")
    p.add_argument("--no-recursive", action="store_false", dest="recursive")
    p.add_argument("--workers", type=int)
    p.add_argument("--fresh", action="store_true", help="Do not skip videos marked processed in the checkpoint")
    return p


def main() -> int:
    args = parser().parse_args()
    config = load_config(args.config)
    if args.inputs:
        config.input.paths = args.inputs
    if args.output:
        config.output.root = args.output
    if args.strategy:
        config.sampling.strategy = args.strategy
    if args.recursive is not None:
        config.input.recursive = args.recursive
    if args.workers:
        config.runtime.workers = args.workers
    if args.fresh:
        config.input.skip_processed = False
        config.runtime.resume = False
    if not config.input.paths:
        raise SystemExit("Provide at least one video or folder, or set input.paths in the config.")
    result = DatasetBuilder(config).run()
    print(f"Dataset root: {result.dataset_root}")
    print(f"Report: {result.report}")
    print(f"Videos: {result.videos}")
    print(f"Samples: {result.samples}")
    print(f"Duplicates: {result.duplicates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

