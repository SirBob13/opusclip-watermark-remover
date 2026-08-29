"""Human-review operations for Dataset Builder outputs."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .paths import DatasetPaths
from .reports import generate_report
from .state import DatasetState


def reject_sample(dataset_root: Path, sample_id: str, reason: str) -> Path:
    paths = DatasetPaths.create(dataset_root)
    state = DatasetState(paths.cache / "state.json")
    samples = state.data.get("samples", [])
    sample = next((item for item in samples if item.get("sample_id") == sample_id), None)
    if sample is None:
        raise KeyError(f"Sample was not found: {sample_id}")

    destination = paths.rejected / sample_id
    destination.mkdir(parents=True, exist_ok=True)
    moved: dict[str, str] = {}
    for name, raw_path in sample.get("files", {}).items():
        source = _resolve_path(dataset_root, raw_path)
        if not source.exists() or not source.is_file():
            continue
        target = destination / source.name
        shutil.move(str(source), str(target))
        moved[name] = str(target)

    state.data["samples"] = [item for item in samples if item.get("sample_id") != sample_id]
    state.data.setdefault("rejected", []).append(
        {"sample_id": sample_id, "reason": reason, "files": moved, "metadata": sample}
    )
    state.save()
    return generate_report(state.data, paths)


def _resolve_path(dataset_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or path.exists():
        return path
    candidate = dataset_root.parent / path
    return candidate if candidate.exists() else path


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="Curate Dataset Builder samples after visual review.")
    command.add_argument("dataset", type=Path, help="Dataset Builder output root")
    command.add_argument("action", choices=("reject",))
    command.add_argument("sample_id")
    command.add_argument("--reason", default="rejected during visual review")
    return command


def main() -> int:
    args = parser().parse_args()
    report = reject_sample(args.dataset, args.sample_id, args.reason)
    print(f"Rejected sample: {args.sample_id}")
    print(f"Updated report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
