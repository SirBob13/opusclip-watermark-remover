# Dataset Builder Guide

This guide explains the Dataset Builder subsystem in the OpusClip Watermark Remover project. It is written for developers, users, and future contributors who need to generate training-ready watermark datasets from video files.

## 1. Overview

The Dataset Builder is a separate subsystem for creating AI training datasets from videos. It scans videos, extracts representative frames, discovers possible watermark regions, saves training images and labels, removes duplicates, writes metadata, and generates reports.

It exists because the current watermark remover uses classical computer vision and inpainting. Future AI detectors, such as YOLOv8, YOLO11, segmentation models, COCO-compatible detectors, or Pascal VOC-compatible models, need a large, diverse, consistently labeled dataset before training can begin. The Dataset Builder prepares that dataset without changing the current watermark removal pipeline.

The Dataset Builder does not remove watermarks from videos. It does not replace `main.py`, `VideoProcessor`, the inpainting backend, or the existing removal workflow. It lives in the independent `dataset_builder/` package and reuses the existing detector where helpful.

Overall workflow:

```text
Input videos or folders
  -> video discovery
  -> streaming frame extraction
  -> watermark candidate discovery
  -> ROI, crop, mask, and label generation
  -> duplicate filtering
  -> metadata and CSV index generation
  -> validation
  -> statistics and HTML report
  -> training-ready dataset folder
```

## 2. Features

Implemented features:

- Single video input.
- Multiple video input.
- Folder input.
- Recursive folder scanning.
- Configurable accepted video extensions.
- Resume support through a checkpoint file.
- Skip already processed videos.
- Fresh rebuild mode.
- Streaming video processing without loading entire videos into RAM.
- Multiple frame extraction strategies:
  - every N frames
  - every N seconds
  - target FPS sampling
  - scene change sampling
  - motion-aware sampling
  - adaptive interval/change sampling
- Minimum frame gap control to reduce near-identical samples.
- Maximum frame cap per video.
- Existing watermark detector integration.
- Full-frame grid scanning around the existing detector.
- Bright low-saturation text fallback detector.
- OpusClip-specific template matching with separate horizontal and vertical reference images.
- Multi-factor candidate validation using template similarity, connected components, geometry, appearance, position prior, and temporal consistency.
- Subtitle-band rejection and small-fragment rejection to reduce false positives from captions, UI text, hair, lights, and bright edges.
- Fragment suppression so vertical slices inside a horizontal OpusClip logo are not saved as separate labels.
- Horizontal and vertical orientation inference.
- ROI crop extraction.
- Expanded crop extraction.
- Optional original frame export.
- Optional binary mask export.
- YOLO detection label generation.
- Per-sample JSON metadata.
- Master CSV index generation.
- Dataset summary CSV generation.
- Dataset statistics JSON generation.
- Label validation.
- HTML processing report.
- Position heatmap generation.
- Preview image generation.
- pHash duplicate filtering.
- SSIM duplicate confirmation.
- Duplicate sample storage.
- Detailed logging to `dataset/logs/dataset_builder.log`.
- Configurable worker count.
- Extensible layout for future segmentation masks and export formats.

## 3. Project Structure

The Dataset Builder source code lives in:

```text
dataset_builder/
  __main__.py
  builder.py
  config.py
  discovery.py
  duplicates.py
  labels.py
  logging_utils.py
  metadata.py
  paths.py
  preview.py
  reports.py
  roi.py
  sampler.py
  scanner.py
  state.py
```

Important source modules:

- `dataset_builder/__main__.py`: command line interface.
- `dataset_builder/builder.py`: main orchestration class.
- `dataset_builder/config.py`: typed configuration and YAML/JSON loading.
- `dataset_builder/scanner.py`: input file and folder discovery.
- `dataset_builder/sampler.py`: frame extraction strategies.
- `dataset_builder/discovery.py`: watermark candidate providers.
- `dataset_builder/roi.py`: ROI, expanded crop, mask, and preview drawing helpers.
- `dataset_builder/duplicates.py`: pHash and SSIM duplicate filtering.
- `dataset_builder/labels.py`: YOLO detection label generation and validation.
- `dataset_builder/metadata.py`: per-sample metadata generation.
- `dataset_builder/reports.py`: CSV, statistics, validation, heatmap, and HTML report generation.
- `dataset_builder/state.py`: checkpoint and resume state.

Generated dataset layout:

```text
dataset/
  images/
  labels/
  metadata/
  csv/
  preview/
  reports/
  roi/
  expanded/
  masks/
  duplicates/
  rejected/
  cache/
  logs/
```

Directory purposes:

- `images/`: full source frames that contain detected watermark samples. These are the primary training images for detection.
- `labels/`: YOLO detection labels for files in `images/`. Each label has the same sample ID as its image and uses `.txt`.
- `metadata/`: per-sample JSON metadata. Each accepted sample gets one metadata file.
- `csv/`: tabular dataset indexes and summaries.
- `preview/`: visual inspection images showing the original frame with detection annotation plus the extracted crop.
- `reports/`: HTML report, dataset statistics JSON, label validation JSON, and heatmap image.
- `roi/`: padded watermark crop around the detected box.
- `expanded/`: larger crop around the watermark, useful for later review or export tooling.
- `masks/`: binary masks when mask generation is enabled. This directory is kept as the future segmentation integration point.
- `duplicates/`: rejected duplicate ROI crops.
- `rejected/`: files moved out of the accepted dataset by the human-review curation command.
- `cache/`: checkpoint state, including processed videos and sample/duplicate state.
- `logs/`: Dataset Builder log files.

## 4. Installation

Recommended Python version:

- Python 3.11 or newer, matching the main project recommendation.

Required Python packages are inherited from `requirements.txt`:

```text
opencv-python>=4.8
numpy>=1.24
Pillow>=10.0
tqdm>=4.66
PyYAML>=6.0
```

Install steps:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

FFmpeg:

- The watermark removal pipeline requires FFmpeg for final audio/video remuxing.
- The Dataset Builder itself does not call FFmpeg directly. It uses OpenCV `VideoCapture` and `VideoWriter` behavior for reading videos.
- FFmpeg is still recommended on a development machine because it helps the wider project and can improve system codec support.

GPU:

- No GPU is required for the current Dataset Builder.
- Current detection, sampling, duplicate filtering, label generation, CSV generation, and reporting run on CPU.
- `requirements-gpu.txt` is optional and is intended for future model-backed detection or training workflows.

Developer test dependency:

- `pytest` is useful for running the test suite, but it is not listed in the runtime requirements.

```powershell
pip install pytest
python -m pytest tests -q
```

## 5. Configuration

The default configuration file is:

```text
dataset_builder.yaml
```

You can also pass a custom YAML or JSON config:

```powershell
python -m dataset_builder --config my_dataset_config.yaml
```

### `input.paths`

Default:

```yaml
paths:
  - input
```

What it does:

- Defines video files or folders to scan when no positional CLI input is provided.

Recommended value:

- Use a folder such as `input` for small jobs.
- Use a dedicated source folder such as `D:\datasets\watermark_videos` for large jobs.

Performance impact:

- More paths mean more files to scan and process.

### `input.recursive`

Default: `true`

What it does:

- Recursively scans subfolders when an input path is a directory.

Recommended value:

- `true` for large organized video collections.
- `false` when you only want the top-level folder.

Performance impact:

- Recursive scanning can discover many more files and increase total processing time.

### `input.extensions`

Code default:

```text
.mp4, .mov, .mkv, .avi, .webm
```

What it does:

- Limits which files are treated as videos.

Recommended value:

- Keep defaults unless your source library uses a known additional extension.

Performance impact:

- Wider extension lists can increase scan time slightly and may include files OpenCV cannot read.

### `input.skip_processed`

Default: `true`

What it does:

- Skips videos marked as `done` in the checkpoint.

Recommended value:

- `true` for normal resumable jobs.
- Use `--fresh` or set this to `false` when rebuilding from scratch.

Performance impact:

- Saves significant time on repeated runs.

### `sampling.strategy`

Default: `fps`

Allowed values:

- `every_n_frames`
- `every_seconds`
- `fps`
- `scene_change`
- `motion`
- `adaptive`

What it does:

- Chooses the frame extraction strategy.

Recommended value:

- `fps` for balanced first runs.
- `adaptive` for diverse footage.
- `scene_change` when videos have strong scene boundaries.
- `motion` when watermark movement or background movement matters.

Performance impact:

- Higher sampling density increases detection work, output size, and processing time.

### `sampling.every_n_frames`

Default: `30`

Used by:

- `every_n_frames`

What it does:

- Extracts one sample candidate every N decoded frames.

Recommended value:

- `30` for roughly one frame per second on 30 FPS video.
- Lower values produce more data.

Performance impact:

- Lower values increase CPU, disk usage, and duplicates.

### `sampling.every_seconds`

Default: `1.0`

Used by:

- `every_seconds`

What it does:

- Extracts one sample candidate every configured number of seconds.

Recommended value:

- `1.0` for general datasets.
- `0.5` when watermarks move quickly.
- `2.0` or higher for very long videos.

Performance impact:

- Lower values increase dataset size and processing time.

### `sampling.fps`

Default: `1.0`

Used by:

- `fps`
- `adaptive`

What it does:

- Targets an approximate sample rate from each video.

Recommended value:

- `1.0` for first-pass dataset generation.
- `2.0` for high-motion or short videos.
- `0.2` to `0.5` for long videos.

Performance impact:

- Higher values produce more frames and more candidate detection work.

### `sampling.scene_threshold`

Default: `0.30`

Used by:

- `scene_change`
- `adaptive`

What it does:

- Controls how much visual change is required to treat a frame as a scene change.

Recommended value:

- `0.30` for strong scene changes.
- `0.15` to `0.25` for more sensitive extraction.

Performance impact:

- Lower thresholds produce more samples.

### `sampling.motion_threshold`

Default: `0.035`

Used by:

- `motion`
- `adaptive`

What it does:

- Controls how much frame-to-frame visual difference is required to sample motion.

Recommended value:

- `0.035` as a balanced default.
- Lower it if motion samples are being missed.
- Raise it if too many similar frames are extracted.

Performance impact:

- Lower thresholds increase output volume and duplicate filtering work.

### `sampling.min_frame_gap`

Default: `8`

What it does:

- Prevents selecting frames too close together.

Recommended value:

- `8` for general video.
- Higher for long videos with many repeated frames.
- Lower for fast-moving watermarks.

Performance impact:

- Higher values reduce dataset size and CPU use.

### `sampling.max_frames_per_video`

Default: `800`

What it does:

- Hard cap on selected frames per video.

Recommended value:

- `800` for long videos.
- `100` to `300` for quick experiments.
- Higher only when source videos are very diverse.

Performance impact:

- Prevents runaway output from long videos.

### `sampling.adaptive_min_confidence`

Code default: `0.35`

Current status:

- Reserved for future adaptive detection behavior.
- Present in config dataclasses for future extension.

### `discovery.use_existing_detector`

Default: `true`

What it does:

- Uses the existing project detector as an assistant.

Recommended value:

- `true` for OpusClip-like watermarks.
- `false` only when testing fallback discovery alone.

Performance impact:

- Adds detector work but improves candidate quality.

### `discovery.scan_full_frame`

Default: `true`

What it does:

- Scans the full frame using grid regions so watermarks outside the original upper-left area can be found.

Recommended value:

- `true` for training datasets because you want positional diversity.

Performance impact:

- Increases detection work per selected frame.

### `discovery.grid_rows`

Default: `3`

What it does:

- Splits full-frame scanning into this many rows.

Recommended value:

- `3` for general use.
- Higher values may help small watermarks but cost more.

### `discovery.grid_cols`

Default: `3`

What it does:

- Splits full-frame scanning into this many columns.

Recommended value:

- `3` for general use.
- Higher values may improve coverage but increase processing time.

### `discovery.min_confidence`

Default: `0.70`

What it does:

- Rejects candidates below the final OpusClip validation confidence.
- This is not raw brightness confidence. It is the combined score after template, structure, geometry, appearance, position, and temporal checks.

Recommended value:

- `0.70` for the current OpusClip-targeted detector.
- This is the recommended strict default for training-ready dataset generation.
- Lower only when manually reviewing rejected edge cases.

Performance impact:

- Lower values produce more samples and more false positives.

### `discovery.max_candidates_per_frame`

Default: `1`

What it does:

- Caps candidate regions saved from a single frame.

Recommended value:

- `1` for the default OpusClip training dataset path.
- Increase only for review/debug runs where multiple possible candidates per frame are useful.

Performance impact:

- Higher values increase output size and duplicate checks.

### `discovery.template_matching_enabled`

Default: `true`

What it does:

- Enables matching against the OpusClip reference templates in `assets/`.
- Template matches are treated as candidates, not automatically accepted labels.

Recommended value:

- Keep `true` for OpusClip dataset building.
- Disable only when testing the older classical detector behavior.

Performance impact:

- Adds CPU work because multiple template scales are scanned per sampled frame.

### `discovery.horizontal_template`

Default: `assets/opusclip_template_current.png`

What it does:

- Reference image for the horizontal OpusClip watermark.

Recommended value:

- Keep the default unless a new OpusClip branding variant needs to be targeted.

Performance impact:

- Larger templates or many variants increase scan time.

### `discovery.vertical_template`

Default: `assets/opusclip_vertical_template.png`

What it does:

- Reference image for the vertical OpusClip watermark.

Recommended value:

- Keep the default for mixed horizontal/vertical collections.

Performance impact:

- Larger templates or many variants increase scan time.

### `discovery.template_match_threshold`

Default: `0.50`

What it does:

- Minimum raw OpenCV template-match score required to emit a template candidate.

Recommended value:

- `0.50` is tuned for the current OpusClip `P` icon and rejects common Minecraft HUD text.
- Increase if template scanning emits too many candidates on noisy footage.

Performance impact:

- Lower values create more candidates for validation.

### `discovery.min_template_score`

Default: `0.18`

What it does:

- Minimum final crop-to-template similarity used as one acceptance signal.

Recommended value:

- Keep the default unless the watermark style changes significantly.

Performance impact:

- Lower values may increase false positives; higher values may miss blurred or transparent watermarks.

### `discovery.min_logo_component_score`

Default: `0.18`

What it does:

- Minimum connected-component evidence that the crop contains OpusClip-like logo/text structure.

Recommended value:

- Keep the default because it is combined with stricter horizontal and vertical validation rules.

Performance impact:

- Minimal.

### `discovery.min_horizontal_width_ratio`

Default: `0.13`

What it does:

- Rejects horizontal candidates that are too narrow relative to the frame width.
- This prevents tiny highlights or short text fragments from becoming positive OpusClip samples.

Recommended value:

- `0.13` for vertical social videos around 1080 pixels wide.
- Lower only when building datasets from much smaller watermarks.

Performance impact:

- Minimal; mainly affects dataset precision.

### `discovery.min_horizontal_height_ratio`

Default: `0.022`

What it does:

- Rejects horizontal candidates that are too short relative to the frame height.

Recommended value:

- `0.022` for current OpusClip-style overlays.
- Lower only when reviewing small or heavily downscaled videos.

Performance impact:

- Minimal; mainly affects dataset precision.

### `discovery.bright_value_threshold`

Code default: `135`

What it does:

- Brightness threshold for the fallback bright-text detector.

Recommended value:

- `135` for translucent or moderately bright watermarks.
- Higher values reduce false positives but may miss faint watermarks.

### `discovery.saturation_threshold`

Code default: `165`

What it does:

- Saturation threshold for the fallback detector.

Recommended value:

- Keep default for white or low-saturation text watermarks.
- Raise only if colored watermarks should be considered.

### `output.root`

Default: `dataset`

What it does:

- Root directory for generated dataset files.

Recommended value:

- Use a new directory per experiment, such as `dataset_v1`, to preserve reproducibility.

Performance impact:

- Put this on a fast disk for large jobs.

### `output.image_format`

Default: `jpg`

What it does:

- Image extension for frames, ROI crops, expanded crops, duplicates, and previews.

Recommended value:

- `jpg` for detection datasets because it saves space.
- `png` if lossless images are required.

Performance impact:

- PNG is larger and slower but lossless.

### `output.jpeg_quality`

Default: `94`

What it does:

- JPEG quality for generated `.jpg` images.

Recommended value:

- `94` for high-quality training images.
- `85` to `90` for very large datasets where disk space matters.

Performance impact:

- Higher quality increases file size.

### `output.roi_padding`

Default: `10`

What it does:

- Adds padding around detected ROI crops and masks.

Recommended value:

- `10` for most watermarks.
- Increase if labels are too tight around antialiasing or glow.

Performance impact:

- Minimal.

### `output.expanded_padding`

Default: `32`

What it does:

- Adds larger context around the watermark in `expanded/` crops.

Recommended value:

- `32` for useful local context.
- Increase when watermarks are large or embedded in complex backgrounds.

Performance impact:

- Larger crops use more disk.

### `output.save_original_frames`

Default: `true`

What it does:

- Saves full frames to `images/`.

Recommended value:

- Keep `true` for training-ready detection datasets.

Performance impact:

- Major disk usage contributor.

### `output.save_masks`

Default: `true`

What it does:

- Saves binary masks to `masks/` when available.

Recommended value:

- Keep `true`; it preserves future segmentation export options.

Performance impact:

- Adds modest disk usage.

### `output.save_previews`

Default: `true`

What it does:

- Saves annotated preview images.

Recommended value:

- Keep `true` for review.
- Disable for very large automated runs after the pipeline is trusted.

Performance impact:

- Adds disk usage and image writing time.

### `duplicates.enabled`

Default: `true`

What it does:

- Enables duplicate detection.

Recommended value:

- Keep `true` for training datasets.

Performance impact:

- Adds CPU work but improves dataset quality.

### `duplicates.phash_threshold`

Default: `8`

What it does:

- Maximum perceptual hash distance before an image is considered a possible duplicate.

Recommended value:

- `8` as a balanced default.
- Lower for stricter duplicate detection.
- Higher for more aggressive duplicate removal.

Performance impact:

- Higher thresholds may trigger more SSIM comparisons.

### `duplicates.ssim_threshold`

Default: `0.94`

What it does:

- Structural similarity threshold used to confirm duplicates.

Recommended value:

- `0.94` for near-identical crops.
- `0.90` for aggressive duplicate removal.
- `0.97` for conservative duplicate removal.

Performance impact:

- SSIM comparisons are more expensive than pHash.

### `duplicates.compare_size`

Default: `128`

What it does:

- Resize dimension for SSIM comparison.

Recommended value:

- `128` for a balance of speed and accuracy.

Performance impact:

- Higher values make duplicate checks slower.

### `runtime.workers`

Default configuration file: `2` (`1` in the Python dataclass fallback)

What it does:

- Number of parallel video workers.

Recommended value:

- `1` for small jobs and debugging.
- `2` for this repository's tested Windows dataset build.
- `2` to `4` for multi-core machines and large input folders.

Performance impact:

- More workers can improve throughput but increase CPU, disk IO, and memory pressure.

### `runtime.resume`

Default: `true`

What it does:

- Loads checkpoint state from `cache/state.json`.

Recommended value:

- Keep `true` for long jobs.
- Use `--fresh` for a clean rebuild.

Performance impact:

- Saves time by avoiding completed videos.

### `runtime.log_level`

Default: `INFO`

What it does:

- Controls logging verbosity.

Recommended value:

- `INFO` for normal runs.
- `DEBUG` for troubleshooting.
- `WARNING` for quiet batch runs.

Performance impact:

- Very verbose logs can add small IO overhead.

## 6. Input

Supported inputs:

- A single video file.
- Multiple video files.
- A folder containing videos.
- Multiple folders.
- Recursive folder trees.

Accepted formats by default:

- `.mp4`
- `.mov`
- `.mkv`
- `.avi`
- `.webm`

Examples:

```powershell
python -m dataset_builder input\video.mp4
python -m dataset_builder input\video1.mp4 input\video2.mp4
python -m dataset_builder input
python -m dataset_builder D:\videos --recursive
python -m dataset_builder D:\videos --no-recursive
```

OpenCV must be able to read each video. If a file extension is accepted but the codec is unsupported, that video will fail and the error will be recorded in the checkpoint/log.

## 7. Running the Tool

The implemented entry point is:

```powershell
python -m dataset_builder [inputs...] [options]
```

Show help:

```powershell
python -m dataset_builder --help
```

Use config defaults:

```powershell
python -m dataset_builder --config dataset_builder.yaml
```

Process the default `input` folder:

```powershell
python -m dataset_builder input --config dataset_builder.yaml
```

Process one video:

```powershell
python -m dataset_builder input\clip.mp4 --output dataset_clip
```

Process several videos:

```powershell
python -m dataset_builder input\a.mp4 input\b.mov input\c.mkv --output dataset_batch
```

Process a folder recursively:

```powershell
python -m dataset_builder D:\source_videos --recursive --output dataset_v1
```

Process only a top-level folder:

```powershell
python -m dataset_builder D:\source_videos --no-recursive --output dataset_top_level
```

Use adaptive sampling:

```powershell
python -m dataset_builder input --strategy adaptive --output dataset_adaptive
```

Use motion sampling:

```powershell
python -m dataset_builder input --strategy motion --output dataset_motion
```

Use multiple workers:

```powershell
python -m dataset_builder input --workers 4 --output dataset_parallel
```

Fresh rebuild:

```powershell
python -m dataset_builder input --fresh --output dataset
```

Reject a false positive after reviewing `preview/`:

```powershell
python -m dataset_builder.curate dataset reject "<sample_id>" --reason "False positive during visual review"
```

Export video-grouped YOLO train, validation, and test splits:

```powershell
python -m dataset_builder.export_yolo dataset --output yolo_dataset --train 0.80 --val 0.15 --test 0.05
```

CLI arguments:

- `inputs`: optional positional video files or folders. These override `input.paths` from config when provided.
- `--config CONFIG`: YAML or JSON config path.
- `--output OUTPUT`: dataset output directory. Overrides `output.root`.
- `--strategy {every_n_frames,every_seconds,fps,scene_change,motion,adaptive}`: sampling strategy override.
- `--recursive`: recursively scan input folders.
- `--no-recursive`: scan only top-level files in input folders.
- `--workers WORKERS`: number of parallel workers.
- `--fresh`: disables checkpoint reuse and skip-processed behavior for this run.

Important note:

- The current Dataset Builder is not invoked through `python main.py dataset`.
- Use `python -m dataset_builder`.

## 8. Processing Pipeline

Step-by-step pipeline:

```text
Read config
  -> discover videos
  -> skip completed videos when resume is enabled
  -> open video with OpenCV
  -> stream frames one at a time
  -> select frames according to sampling strategy
  -> generate raw candidates from templates, existing detector, and bright-text scan
  -> validate candidates against OpusClip-specific visual evidence
  -> suppress fragments and deduplicate overlapping candidates
  -> extract ROI crop
  -> extract expanded crop
  -> generate mask when enabled
  -> generate YOLO detection label
  -> run duplicate filtering
  -> write image, label, crop, mask, preview
  -> write per-sample metadata
  -> update checkpoint
  -> generate master CSV
  -> validate labels and paths
  -> generate statistics JSON
  -> generate summary CSV
  -> generate HTML processing report
```

Frame extraction:

- `every_n_frames`: selects frames by frame interval.
- `every_seconds`: selects frames by time interval.
- `fps`: selects frames to approximate a target sample rate.
- `scene_change`: selects frames when visual difference exceeds `scene_threshold`.
- `motion`: selects frames when visual difference exceeds `motion_threshold`.
- `adaptive`: combines interval sampling with change-based sampling.

Watermark candidate detection:

- `TemplateScanProvider` scans the frame using `assets/opusclip_template_current.png` and `assets/opusclip_vertical_template.png` at multiple scales.
- `ExistingDetectorProvider` reuses the classical `WatermarkDetector` and optional grid scanning as a raw candidate source.
- `BrightTextProvider` finds bright low-saturation connected regions, but these are only candidates.
- `OpusClipValidationProvider` decides whether a candidate becomes a saved training label.
- Validation checks template similarity, OpusClip-like connected components, geometry, appearance, position prior, subtitle-band overlap, and temporal consistency.
- Horizontal candidates must be large enough to represent a real OpusClip mark; tiny bright fragments are rejected.
- Vertical slices that overlap a validated horizontal OpusClip mark are suppressed so one logo does not produce multiple incorrect labels.
- Candidates are sorted by final validation confidence and deduplicated by overlap.

ROI extraction:

- The detected box is padded into a training crop.
- A larger expanded crop is also saved.
- Masks are generated from bright foreground pixels within the detected region when enabled.

Duplicate filtering:

- pHash quickly finds visually similar samples.
- SSIM confirms duplicates.
- Duplicate crops are written to `duplicates/` and excluded from accepted training samples.

Validation:

- Label files must exist.
- Original image files must exist.
- Metadata files must exist.
- YOLO label values must be numeric and normalized to `0..1`.
- ROI coordinates must be inside image bounds and non-empty.

## 9. Output

Generated folders:

- `images/`: full training images.
- `labels/`: YOLO detection labels.
- `metadata/`: JSON metadata per sample.
- `csv/`: master CSV and summary CSV.
- `preview/`: annotated review images.
- `reports/`: report files and heatmap.
- `roi/`: padded watermark crops.
- `expanded/`: expanded context crops.
- `masks/`: binary masks for future segmentation support.
- `duplicates/`: duplicate crops removed from accepted samples.
- `rejected/`: samples removed by `dataset_builder.curate`, grouped by sample ID with the rejection reason retained in checkpoint state.
- `cache/`: resume state.
- `logs/`: logs.

Generated files:

- `images/<sample_id>.jpg`: full source frame.
- `labels/<sample_id>.txt`: YOLO detection label for the full frame.
- `metadata/<sample_id>.json`: sample metadata.
- `roi/<sample_id>.jpg`: padded watermark crop.
- `expanded/<sample_id>.jpg`: expanded watermark crop.
- `masks/<sample_id>.png`: binary mask when enabled.
- `preview/<sample_id>.jpg`: annotated preview.
- `duplicates/<sample_id>.jpg`: duplicate ROI crop.
- `csv/dataset_index.csv`: master dataset index.
- `csv/dataset_summary.csv`: summary metrics.
- `reports/dataset_statistics.json`: machine-readable statistics.
- `reports/label_validation.json`: validation result and issues.
- `reports/position_heatmap.png`: visual heatmap of watermark locations.
- `reports/processing_report.html`: human-readable report.
- `cache/state.json`: checkpoint state.
- `logs/dataset_builder.log`: processing log.

## 10. CSV Documentation

The master index is:

```text
csv/dataset_index.csv
```

Columns:

- `image_path`: path to the full training image in `images/`.
- `label_path`: path to the YOLO detection label in `labels/`.
- `mask_path`: path to the binary mask in `masks/`, if saved.
- `metadata_path`: path to the per-sample JSON metadata.
- `video_name`: source video file name.
- `frame_number`: zero-based frame index in the source video.
- `timestamp`: timestamp in seconds.
- `image_width`: full source frame width.
- `image_height`: full source frame height.
- `watermark_present`: `true` for accepted samples.
- `watermark_orientation`: inferred orientation, usually `horizontal` or `vertical`.
- `watermark_position`: bucketed position, such as `top_left`, `top_center`, `center`, or `bottom_right`.
- `roi_x`: detected box left coordinate in pixels.
- `roi_y`: detected box top coordinate in pixels.
- `roi_width`: detected box width in pixels.
- `roi_height`: detected box height in pixels.
- `detector_confidence`: confidence score from the discovery provider.
- `extraction_method`: frame sampling strategy, such as `fps`, `adaptive`, or `motion`.
- `duplicate_score`: duplicate score, `0.0` for accepted non-duplicate samples.
- `processing_date`: UTC ISO timestamp when the sample metadata was created.

The summary table is:

```text
csv/dataset_summary.csv
```

It contains two columns:

- `metric`: statistic name.
- `value`: statistic value, JSON-encoded when nested.

## 11. Metadata

Each accepted sample gets a JSON file:

```text
metadata/<sample_id>.json
```

Example:

```json
{
  "sample_id": "clip_ab12cd34ef_f00000120_00",
  "source_video": "D:\\videos\\clip.mp4",
  "video_name": "clip.mp4",
  "frame_number": 120,
  "timestamp": 4.0,
  "image_resolution": {
    "width": 1920,
    "height": 1080
  },
  "watermark_present": true,
  "roi_coordinates": {
    "x1": 80,
    "y1": 45,
    "x2": 320,
    "y2": 95
  },
  "roi_size": {
    "width": 240,
    "height": 50
  },
  "padded_roi_coordinates": {
    "x1": 70,
    "y1": 35,
    "x2": 330,
    "y2": 105
  },
  "expanded_roi_coordinates": {
    "x1": 48,
    "y1": 13,
    "x2": 352,
    "y2": 127
  },
  "normalized_roi": {
    "x1": 0.0416666667,
    "y1": 0.0416666667,
    "x2": 0.1666666667,
    "y2": 0.087962963
  },
  "label": {
    "format": "yolo_detection",
    "class_id": 0,
    "class_name": "watermark"
  },
  "extraction_strategy": "fps",
  "extraction_reason": "fps_sample",
  "detector_confidence": 0.86,
  "detector": "existing_detector_grid",
  "watermark_orientation": "horizontal",
  "watermark_position": "top_left",
  "duplicate_score": 0.0,
  "processing_date": "2026-08-10T02:13:43.682378+00:00",
  "files": {
    "original_frame": "dataset\\images\\clip_ab12cd34ef_f00000120_00.jpg",
    "label": "dataset\\labels\\clip_ab12cd34ef_f00000120_00.txt",
    "roi": "dataset\\roi\\clip_ab12cd34ef_f00000120_00.jpg",
    "expanded_crop": "dataset\\expanded\\clip_ab12cd34ef_f00000120_00.jpg",
    "mask": "dataset\\masks\\clip_ab12cd34ef_f00000120_00.png",
    "preview": "dataset\\preview\\clip_ab12cd34ef_f00000120_00.jpg",
    "metadata": "dataset\\metadata\\clip_ab12cd34ef_f00000120_00.json"
  },
  "duplicate": null
}
```

Important metadata fields:

- `sample_id`: stable sample identifier.
- `source_video`: resolved absolute source path.
- `video_name`: source file name.
- `frame_number`: frame index.
- `timestamp`: timestamp in seconds.
- `image_resolution`: full frame size.
- `watermark_present`: accepted samples are positive examples.
- `roi_coordinates`: raw detected bounding box.
- `normalized_roi`: normalized box coordinates.
- `label`: label format and class information.
- `detector_confidence`: candidate confidence.
- `watermark_orientation`: inferred orientation.
- `watermark_position`: position bucket.
- `files`: generated artifact paths.

## 12. Reports

The main report is:

```text
reports/processing_report.html
```

It includes:

- training readiness status
- total videos
- processed videos
- extracted frames
- accepted watermark samples
- duplicate count
- duplicate percentage
- average watermark size
- orientation counts
- position counts
- resolution distribution
- confidence distribution
- label validation status
- future export compatibility list
- watermark position heatmap
- label validation issue list

Machine-readable statistics:

```text
reports/dataset_statistics.json
```

Important fields:

- `training_ready`: true when there is at least one sample and validation has no issues.
- `total_videos`: number of videos seen in state.
- `processed_videos`: number completed successfully.
- `extracted_frames`: number of frames processed according to state.
- `extracted_watermark_samples`: accepted samples.
- `duplicates`: duplicate samples rejected.
- `duplicate_percentage`: duplicate percentage across accepted plus duplicate samples.
- `average_watermark_size`: average detected box area in pixels.
- `orientation_counts`: horizontal/vertical/unknown counts.
- `position_counts`: top/middle/bottom and left/center/right buckets.
- `resolution_distribution`: source frame resolutions.
- `confidence_distribution`: min/max/average confidence.
- `label_validation`: validation summary.
- `supported_future_exports`: YOLO Detection, YOLO Segmentation, COCO, and Pascal VOC.

Label validation:

```text
reports/label_validation.json
```

It reports:

- whether the dataset is valid
- number of checked samples
- number of issues
- detailed issue list
- label format
- future export targets

Heatmap:

```text
reports/position_heatmap.png
```

The heatmap shows where watermarks appear across the normalized frame area. It helps reveal positional bias. A good general detector dataset should not contain only top-left marks.

## 13. Performance

CPU usage:

- Frame decoding uses OpenCV.
- Sampling, detection, ROI extraction, duplicate checks, and reports run on CPU.
- Full-frame grid scanning and duplicate SSIM checks are the most expensive parts.

RAM usage:

- The builder streams frames one at a time and does not load entire videos into memory.
- Duplicate filtering stores compact hashes and resized grayscale comparison images.
- More workers increase memory use.

Parallel workers:

- Use `--workers N` or `runtime.workers`.
- Each worker processes one video at a time.
- Start with `2` workers on typical machines.
- Increase only if CPU and disk usage remain comfortable.

GPU usage:

- No GPU is used by the current builder.
- GPU dependencies are optional and reserved for future AI-assisted detection or training.

Performance recommendations:

- Use `fps` strategy at `1.0` for initial dataset generation.
- Use `adaptive` when videos are long and visually varied.
- Keep `duplicates.enabled: true`.
- Use `max_frames_per_video` to prevent huge outputs from long videos.
- Put output on an SSD.
- Use `--workers 1` while debugging.
- Disable `save_previews` only after you trust the pipeline.
- Increase `discovery.min_confidence` if too many false positives are being saved.
- Reduce `grid_rows` and `grid_cols` if detection is too slow.

## 14. Troubleshooting

### `ModuleNotFoundError: No module named 'cv2'`

Cause:

- `opencv-python` is not installed in the active Python environment.

Fix:

```powershell
pip install -r requirements.txt
```

### `ModuleNotFoundError: No module named 'yaml'`

Cause:

- `PyYAML` is missing.

Fix:

```powershell
pip install PyYAML
```

### No videos are discovered

Possible causes:

- Input path is wrong.
- Files use unsupported extensions.
- Recursive scanning is disabled.

Fixes:

```powershell
python -m dataset_builder D:\videos --recursive
```

Or add extensions in config:

```yaml
input:
  extensions:
    - .mp4
    - .mov
    - .mkv
    - .avi
    - .webm
```

### Video fails to open

Possible causes:

- OpenCV cannot read the codec.
- File is corrupted.
- Path contains an inaccessible file.

Fixes:

- Try converting the video to H.264 MP4 with FFmpeg.
- Confirm the file opens in a normal video player.
- Check `dataset/logs/dataset_builder.log`.

### FFmpeg issues

The Dataset Builder does not directly require FFmpeg, but FFmpeg is useful for converting incompatible videos.

Install FFmpeg on Windows:

```powershell
winget install Gyan.FFmpeg
```

Example conversion:

```powershell
ffmpeg -i input_bad.mov -c:v libx264 -pix_fmt yuv420p -c:a copy input_fixed.mp4
```

### Too many false positives

Fixes:

- Raise `discovery.min_confidence`.
- Lower `discovery.max_candidates_per_frame`.
- Disable `scan_full_frame` for narrow experiments.
- Review `preview/` before training.

### Too few samples

Fixes:

- Lower `discovery.min_confidence`.
- Use `adaptive` or `motion` sampling.
- Increase `sampling.fps`.
- Lower `scene_threshold` or `motion_threshold`.
- Increase `max_frames_per_video`.

### Too many duplicate-looking samples

Fixes:

- Lower `duplicates.phash_threshold` for stricter pHash matching.
- Lower `duplicates.ssim_threshold` for more aggressive duplicate rejection.
- Increase `min_frame_gap`.
- Lower `sampling.fps`.

### Memory errors

Fixes:

- Reduce `runtime.workers`.
- Lower `max_frames_per_video`.
- Use JPEG output.
- Process smaller batches into separate dataset folders.

### Processing is slow

Fixes:

- Reduce `grid_rows` and `grid_cols`.
- Set `scan_full_frame: false` for focused datasets.
- Use `fps` with a lower sample rate.
- Disable previews for trusted large runs.
- Use an SSD.

### Dataset is not training-ready

Check:

```text
reports/label_validation.json
reports/dataset_statistics.json
```

Common causes:

- Missing image files.
- Missing label files.
- Missing metadata paths.
- Invalid normalized YOLO labels.
- ROI outside image bounds.

Fix:

- Rebuild with `--fresh`.
- Inspect logs.
- Remove or fix problematic samples.

## 15. Best Practices

High-quality AI datasets are not just large. Diversity and label correctness matter more than raw image count.

Recommended video diversity:

- Use videos from different sources.
- Include different editing styles.
- Include different compression levels.
- Include different aspect ratios.
- Include different resolutions, such as 720p, 1080p, vertical mobile video, and square clips.

Recommended watermark diversity:

- Horizontal watermarks.
- Vertical watermarks.
- Small watermarks.
- Large watermarks.
- Top, bottom, left, right, and center positions.
- Opaque watermarks.
- Transparent or low-opacity watermarks.
- White watermarks.
- Slightly colored watermarks.
- Watermarks over dark backgrounds.
- Watermarks over bright backgrounds.
- Dynamic moving watermarks.
- Appearing and disappearing watermarks.
- Watermarks that rotate or change layout.

Sampling recommendations:

- Start with `fps` at `1.0`.
- Review previews.
- If many samples look identical, increase `min_frame_gap` or reduce `fps`.
- If dynamic watermarks are missed, use `adaptive` or `motion`.
- If scene coverage is weak, use `scene_change`.

Quality recommendations:

- Review `preview/` before training.
- Inspect `csv/dataset_index.csv`.
- Check `reports/label_validation.json`.
- Remove false positives before training.
- Keep duplicate filtering enabled.
- Avoid training on thousands of nearly identical frames.
- Prefer 2,000 diverse samples over 20,000 near-duplicates.

Why diversity beats size:

- A model trained only on top-left white horizontal watermarks may fail on center, bottom, vertical, transparent, or moving watermarks.
- Near-duplicates inflate metrics without improving real-world performance.
- Diverse samples teach the model the concept of a watermark across layouts, backgrounds, sizes, and visibility patterns.

## 16. Next Step

After generating a dataset, do not train immediately. Use this recommended workflow:

1. Open `reports/processing_report.html`.
2. Confirm `training_ready` is `true`.
3. Open `reports/label_validation.json`.
4. Confirm `issue_count` is `0`.
5. Review a sample of images in `preview/`.
6. Review `csv/dataset_index.csv` for suspicious values or missing paths.
7. Remove obvious false positives or bad samples.
8. Check distribution balance:
   - orientations
   - positions
   - resolutions
   - confidence ranges
   - video sources
9. Split the dataset into train, validation, and test sets.
10. Choose a detector architecture.
11. Export into the required training format.
12. Train a model such as YOLOv8, YOLO11, or another detector.
13. Evaluate on a held-out test set from videos not used in training.
14. Use errors from evaluation to decide what new videos should be added.

Suggested split:

```text
train: 70%
validation: 20%
test: 10%
```

Keep the test split source-independent when possible. If frames from the same video appear in both train and test, metrics can look better than real-world performance.

Future training/export work should build on the generated structure:

- `images/` and `labels/` already support YOLO detection.
- `masks/` is reserved for segmentation.
- `metadata/` and `csv/dataset_index.csv` preserve enough context for COCO and Pascal VOC export tools.
- `reports/` provides validation and distribution checks before training.

Training is intentionally not implemented in this project phase. The Dataset Builder prepares the data so future training tools can consume it without rebuilding the dataset.
