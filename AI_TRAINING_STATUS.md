# Local AI Detection and Removal

## Scope

This work belongs to `codex/manual-removal-optimization`. The collaborator's
`codex/initial-release` branch is not changed. YOLO detects watermark boxes;
it does not reconstruct the image hidden by the watermark. Removal offers
OpenCV Telea on the CPU and an optional real Big-LaMa TorchScript backend
on GPU or CPU, with optional NVIDIA final video encoding. ProPainter remains
a fallback placeholder, not a working temporal inpainting integration.

## Dataset

`training/prepare_combined.py` combines the Dataset Builder's indexed samples
with saved manual annotations. It preserves original files and refuses to
overwrite an existing export. The local export is `yolo_opus_combined`.

For detector refinement, `--vertical-repeat 4` creates the local
`yolo_opus_balanced` export. Repetition applies only to vertical training
samples; validation and test remain unchanged.

| Split | Images | Horizontal boxes | Vertical boxes |
| --- | ---: | ---: | ---: |
| Train | 251 | 230 | 21 |
| Validation | 59 | 51 | 8 |
| Test | 32 | 30 | 2 |

There are 32 canonical video groups. All frames of a group remain in one
split. Source names are normalized to keep apostrophe/punctuation variants
together. Manual labels take priority over automatic labels for the same
video/frame. An exact image-hash audit found no cross-split duplicates.

The 215 manual images were screened using contact sheets. Ten uncertain or
loosely annotated transition frames were excluded via
`training/review_exclusions.json`; originals were not deleted. This is visual
screening, not a claim of pixel-perfect annotation. Automatic samples retain
their pseudo-label provenance in `manifest.json`.

Limitations: multiple clips share Minecraft source streams; splitting by clip
does not eliminate source-stream leakage. Most marks are at the top left in
portrait video. There are no reviewed watermark-free full-frame negatives,
and only two vertical test examples. Scores on this dataset are preliminary.
Do not use the test split repeatedly to choose hyperparameters.

## Local Setup

The existing `.venv` is preserved. The separate `.venv-ai` uses Python 3.12.
The tested GPU host has a GTX 1660 Ti with 6 GB VRAM.

```powershell
cd "C:\Users\mohme\Desktop\opusclip-watermark-remover"
uv venv --python 3.12 .venv-ai
uv pip install --python .venv-ai\Scripts\python.exe torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-ai\Scripts\python.exe -r requirements-ai.txt
```

FFmpeg and FFprobe are required for video processing. The model does not
require uploading videos to a cloud service. Ultralytics pretrained weights
are downloaded on first training use. Review upstream licensing before
distributing the application or weights commercially.

## Reproduce

Run preparation once, or use `--output` with a new directory for a new export.

```powershell
.\.venv-ai\Scripts\python.exe training/prepare_combined.py
.\.venv-ai\Scripts\python.exe training/train_yolo.py --data yolo_opus_combined/dataset.yaml --epochs 40 --imgsz 640 --batch 4 --workers 0 --device 0 --no-amp --name opusclip_combined_v1
.\.venv-ai\Scripts\python.exe training/evaluate_yolo.py --model runs/watermark/opusclip_combined_v1/weights/best.pt --data yolo_opus_combined/dataset.yaml
.\.venv-ai\Scripts\python.exe -m training.compare_detectors --model runs/watermark/opusclip_combined_v1/weights/best.pt
```

`--no-amp` disables mixed precision; it is the default for this GTX setup.
Training has a fixed seed and disables horizontal/vertical flips of logo
text. Validation selects the best checkpoint. Evaluation then measures the
held-out test split. The comparison script uses operational confidence
thresholds and IoU >= 0.5, with classical detection on the left and YOLO on
the right in its preview images (green labels, red predictions).

## Application

When trained weights are available at `models/opusclip_yolo11n.pt`, double-click
`run_ai.bat`. It selects the AI environment, weights, and GPU for automatic
detection, while retaining manual selection. This launcher defaults to LaMa;
the interface's Removal engine selector switches between `lama` and the
faster `opencv`. The ordinary launcher still defaults to OpenCV.

```powershell
.\.venv-ai\Scripts\python.exe main.py --input "clips/video.mp4" --model models/opusclip_yolo11n.pt --device 0
.\.venv-ai\Scripts\python.exe main.py --input "clips/video.mp4" --manual
.\.venv-ai\Scripts\python.exe main.py --input "clips/video.mp4" --manual --backend lama
```

Without `--model`, the classical detector remains available. For CPU-only
inference use `--device cpu`. The YAML `detection` section accepts
`model_path` (default empty), `model_device` (default `cpu`), `model_imgsz`
(640), and `model_confidence` (0.6). Higher confidence generally trades
recall for fewer false positives. Increasing image size costs GPU memory
and inference time. Automatic mode currently consumes the best candidate
per sampled frame; simultaneous multiple watermarks are not fully supported.

The automatic scanner reports its own progress, then rendering reports frame
progress. Joining/final encoding uses an activity indicator because those
subprocesses do not currently provide a true percentage. Failed jobs are
shown as failed; overlapping jobs in the same window are blocked.

`--lossless-intermediates` (also a GUI checkbox) uses FFV1/Matroska temporary
chunks before the final H.264 encode. It avoids the original lossy MP4V
intermediate encode. It is enabled by `run_ai.bat`, but remains off by default
in the standard CLI/config for compatibility. Temporary disk usage is much
higher. Resuming with a different intermediate codec is rejected: restart
without `--resume`. The final H.264 output is still lossy.

## Manual and Mask Changes

- Empty manual keyframes survive profile save/load, permitting absence.
- Vertical masks are filtered along the text direction.
- Text-band filtering retains complete connected glyphs instead of slicing
  off the taller OpusClip icon.
- Inpainting runs inside a mask bounding box plus context rather than across
  the entire frame. This does not turn Telea into a neural reconstruction model.

`python -m training.benchmark_removal` saves real-frame ROI comparisons in
`output/ai_review/removal`: original, red mask overlay, repaired crop. Its
benchmark isolates inpainting, disables feathering for a fair comparison,
and excludes decode, mask generation, and encode time. Unmasked pixels were
exactly preserved in all six checked frames. Large marks over faces or
textured backgrounds can still leave visible blur or temporal flicker.

## Optional Neural Removal

The adapter uses the existing [LaMa research model](https://github.com/advimman/lama)
and the TorchScript checkpoint published by
[simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting).
No LaMa training was performed here. Its wrapper package is not required:
its old NumPy/Pillow constraints conflict with this application's stack.

The 196 MB upstream checkpoint is local-only and excluded from Git. Download
it once, from the repository root, if it is missing:

```powershell
curl.exe -L --fail --output models/big-lama.pt https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
```

`processing.lama_model_path` defaults to `models/big-lama.pt`;
`lama_device` defaults to `auto` (CUDA if available and `use_gpu` is true);
`lama_context` defaults to 96 pixels; `lama_max_size` defaults to 512.
The adapter crops around the mask, downsizes only when needed, pads to a
multiple of eight, uses FP32, and composites only masked pixels back into
the original frame. Missing weights or inference errors are reported instead
of silently pretending to use neural removal.

LaMa is slower than Telea, and is a still-image model: reconstruction may
flicker in motion or invent texture. Six real-frame previews are available
in `output/ai_review/lama`. All six preserved unmasked pixels exactly.
Benchmark timings taken while detector training was also using the GPU are
not representative of isolated rendering throughput.

## Artifacts and Release Gate

Local data, environments, videos, and training runs are excluded from Git.
`manifest.json` records source paths, split, video group, and annotation origin.
Training produces `results.csv`, plots, `best.pt`, and `last.pt`; evaluation
produces `metrics.json`. Detection and removal are separate quality gates:
good box metrics do not prove clean video reconstruction.

Before claiming broad readiness, add independent source streams, reviewed
negative frames, varied logo positions/resolutions and transparency, and more
vertical test clips. Review complete rendered transitions, not only stills.

## Recorded Evaluation

### Vertical refinement (current bundled model)

The Dataset Builder mined every video in `clips` with the previous detector as
a proposal source. Geometry, temporal-consistency, duplicate, and full contact
sheet review reduced 593 proposed vertical samples to 504 accepted samples.
The combined `yolo_opus_vertical_v3` export contains 609 train, 127 validation,
and 115 test images. Video groups remain isolated between splits.

The current `models/opusclip_yolo11n.pt` was fine-tuned for 20 epochs from the
accepted v1 checkpoint. Validation produced precision 1.000, recall 0.974,
mAP50 0.993, and mAP50-95 0.739. At the application's operational threshold on
the original held-out test, it matched 31/32 boxes with one false positive and
matched one of the two vertical boxes. On the expanded held-out test it matched
111/115 boxes with two false positives, including 81/85 vertical boxes.

Timeline analysis found the real intro transition starts near 4.4 seconds in
most available clips, while detector confidence can arrive later. Automatic
tracking now pre-activates a confirmed early vertical track at 4.0 seconds and
adds short pre/post-roll around all detected segments. Prediction is conditional
on a confirmed early vertical detection, so unrelated videos are not masked just
because they pass the four-second timestamp.

A complete 31.4-second, 1080x1920, 60 fps clip was rendered with the bundled
model. Visual checks at 3.8-8.0 seconds showed an unchanged clean frame before
the intro, then continuous removal through the vertical-to-horizontal animation.
The output retained its AAC audio and source duration.

### Previous baseline

The accepted `opusclip_combined_v1` checkpoint completed 40 epochs. At the
Ultralytics metric sweep, validation produced precision 0.998, recall 0.966,
mAP50 0.993, and mAP50-95 0.663. The untouched test split produced precision
0.969, recall 0.966, mAP50 0.979, and mAP50-95 0.694.

At the application's operational confidence threshold (0.60) and IoU 0.50,
YOLO matched 30/32 test boxes with no false positives; the classical detector
matched 9/32 with 6 false positives. Both missed the two vertical test boxes
at that threshold. A second balanced fine-tune was evaluated and rejected:
it did not improve operational vertical recall and reduced test mAP50-95 to
0.656. The application therefore ships the first checkpoint.

An eight-second held-out clip was rendered end to end with the accepted model:
480 input and output frames at 60 fps and 1080x1920, with AAC audio retained.
The sampled comparison showed horizontal and vertical removal during their
visible intervals. Its artifacts are local under `output/ai_review`; this is a
targeted acceptance test, not proof of broad generalization.
