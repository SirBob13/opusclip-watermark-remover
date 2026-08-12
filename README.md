# OpusClip Watermark Remover (local)

This Windows-friendly Python application removes an OpusClip watermark from videos you own or are authorized to edit. It runs locally: video frames, masks, and metadata are never sent to a service.

## Features

- Conservative upper-left detector using HSV white-pixel analysis, morphology, horizontal-shape filtering, and multi-frame spatial consistency.
- Mask preview and multi-keyframe manual OpenCV selection for moving/changing watermarks.
- Chunked processing with resumable checkpoints, original resolution/FPS, H.264 output, and FFmpeg audio remuxing.
- OpenCV Telea inpainting works with the small base install. The architecture exposes `InpaintingBackend`, `LamaBackend`, and `ProPainterBackend` so model integrations can be added without changing detection/encoding.
- Tkinter launcher, logs in `logs/latest.log`, CUDA detection, and a benchmark mode.

## Requirements and Windows installation

Install Python 3.11+ and FFmpeg, then run:

```powershell
winget install Gyan.FFmpeg
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Or double-click `install.bat`. Verify FFmpeg with `ffmpeg -version`. For NVIDIA GPU/model work, install a CUDA-compatible PyTorch command from [PyTorch](https://pytorch.org/get-started/locally/), then `pip install -r requirements-gpu.txt`. CUDA is detected automatically; the baseline OpenCV backend is CPU-based and always remains available.

## Usage

```powershell
python main.py                         # file picker
python main.py --input input\video.mp4
python main.py --input input\video.mp4 --output output\clean.mp4
python main.py --input input\video.mp4 --test-detection
python main.py --input input\video.mp4 --manual
python main.py --input input\video.mp4 --benchmark
python main.py --input input\video.mp4 --resume  # continue an interrupted run
python main.py --gui
```

`--test-detection` writes `output/debug/frame_original.jpg`, `frame_mask.jpg`, and `frame_overlay.jpg`. Automatic detection only proceeds at the configurable 80% confidence threshold; otherwise use `--manual`.

### Dynamic manual watermark selection

For a watermark that moves or changes from horizontal to vertical, run `python main.py --input input\video.mp4 --manual`. Nine time-spaced frames appear. On each, drag a region and press **Enter** or **Space** to commit it; then draw another region if needed. Press **Esc** only when that frame is complete. The app linearly interpolates matching boxes between selected keyframes, so the mask follows movement, size, and orientation changes. The normalized multi-keyframe data is saved to `config.json`. On later runs, the dense automatic tracker is preferred; the manual profile is used only if automatic detection is uncertain.

## How it works

`WatermarkDetector` limits analysis to the normalized upper-left ROI, thresholds bright low-saturation pixels, connects glyphs with morphology, rejects implausible components, and selects a median box from sampled frames. `mask_generator` masks only qualifying watermark pixels inside that box, with small edge dilation. In manual dynamic mode, `MaskTracker` interpolates selected keyframe regions and rebuilds their precise masks per frame. `VideoProcessor` decodes and writes short chunks, checkpoints progress, applies an `InpaintingBackend`, joins chunks locally, and asks FFmpeg to mux the original audio.

The OpenCV backend uses genuine Telea image inpainting—not a blur, crop, or cover—but a dedicated temporal model will generally produce better reconstructions over moving backgrounds. `lama` and `propainter` currently use the same safe local fallback until their licensed model/runtime is installed and connected; selecting them never uploads anything. Put a visual target screenshot at `assets/reference.png` if you have one. `assets/opusclip_template.png` is an optional future template signal; the detector works without it.

## Settings and troubleshooting

Edit `config.yaml` to tune ROI, padding, confidence, chunk size, CRF, preset, or requested backend. Dynamic detection analyzes the entire video at `detection.dynamic_samples_per_second` (default 16); this prioritizes fast-moving watermark tracking at the cost of a longer initial analysis. `max_dynamic_samples` (default 5000) bounds this cost for long videos. Use lower CRF (e.g. 16) for larger/higher-quality H.264 files. If FFmpeg is missing, install it with the command above and restart the shell. If detection misses the mark, run test detection first, then manual selection. Normal runs start fresh; use `--resume` only to continue an interrupted job from `temp/<video>_job`.

## Layout

`src/detector.py` detects; `mask_generator.py` creates the pixel mask; `tracker.py` stabilizes it; `inpainting.py` provides the backend contract; `video_processor.py` orchestrates chunks; `ffmpeg_utils.py` probes/remuxes; `gpu.py`, `preview.py`, `gui.py`, and `utils.py` provide support. Model setup notes belong in `models/README.md`.
# Collecting a YOLO Dataset with Manual Dynamic Selection

Manual Dynamic Selection can capture the full original keyframes and YOLO labels for future detector training. Capture is enabled by default in `config.yaml` under `dataset_capture`; set `enabled: false` or `save_manual_frames: false` to disable it. Samples are written to `dataset/review/images`, `dataset/review/labels`, and review overlays to `dataset/review/preview`. Images are never cropped or resized. Labels use class `0` (`opusclip`) followed by normalized `x_center y_center width height`.

Review samples before promotion. Move all reviewed pairs with `python tools/promote_dataset_samples.py train`, or specify stems with `--sample`. Statistics are available with `python tools/dataset_stats.py`. Duplicate source-video/frame/box combinations are skipped and audited in `dataset/metadata.jsonl`.
