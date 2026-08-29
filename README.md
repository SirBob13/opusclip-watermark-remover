# OpusClip Watermark Remover (local)

This Windows-friendly Python application removes an OpusClip watermark from videos you own or are authorized to edit. It runs locally: video frames, masks, and metadata are never sent to a service.

## Features

- Conservative upper-left detector using HSV white-pixel analysis, morphology, horizontal-shape filtering, and multi-frame spatial consistency.
- Mask preview and multi-keyframe manual OpenCV selection for moving/changing watermarks.
- Chunked processing with resumable checkpoints, original resolution/FPS, H.264 output, FFmpeg audio remuxing, and automatic NVIDIA NVENC final encoding when available.
- OpenCV Telea inpainting works with the small base install. The architecture exposes `InpaintingBackend`, `LamaBackend`, and `ProPainterBackend` so model integrations can be added without changing detection/encoding.
- Tkinter launcher with live render progress, logs in `logs/latest.log`, GPU detection, and a benchmark mode.

## Requirements and Windows installation

Install Python 3.11+ and FFmpeg, then run:

```powershell
winget install Gyan.FFmpeg
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Or double-click `install.bat`. Verify FFmpeg with `ffmpeg -version`. If FFmpeg includes `h264_nvenc` and `processing.use_gpu` is enabled, the final encode/remux step uses the NVIDIA encoder automatically. The baseline OpenCV inpainting backend is still CPU-based; GPU inpainting requires a future local model backend such as LaMa or ProPainter. For NVIDIA model work, install a CUDA-compatible PyTorch command from [PyTorch](https://pytorch.org/get-started/locally/), then `pip install -r requirements-gpu.txt`.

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

For a watermark that moves or changes from horizontal to vertical, run `python main.py --input input\video.mp4 --manual`. The app shows time-spaced frames plus extra detector-hit frames so short-lived vertical or transition layouts are less likely to be missed. Green rectangles are only visual hints; you still decide the final boxes. On each frame, drag a region and press **Enter** or **Space** to commit it; then draw another region if needed. Press **Esc** only when that frame is complete, including frames where no watermark is visible. The app linearly interpolates matching boxes between selected keyframes, so the mask follows movement, size, and orientation changes. The normalized multi-keyframe data is saved to `config.json`. On later runs, the dense automatic tracker is preferred; the manual profile is used only if automatic detection is uncertain.

## How it works

`WatermarkDetector` limits analysis to the normalized upper-left ROI, thresholds bright low-saturation pixels, connects glyphs with morphology, rejects implausible components, and selects a median box from sampled frames. `mask_generator` masks only qualifying watermark pixels inside that box, filters broad non-logo regions, keeps the dominant text band, and applies controlled edge dilation. In manual dynamic mode, `MaskTracker` interpolates selected keyframe regions and rebuilds their precise masks per frame. `VideoProcessor` decodes and writes short chunks, checkpoints progress, applies an `InpaintingBackend`, joins chunks locally, and asks FFmpeg to mux the original audio with `h264_nvenc` when available.

The OpenCV backend uses genuine Telea image inpainting—not a blur, crop, or cover—but a dedicated temporal model will generally produce better reconstructions over moving backgrounds. `lama` and `propainter` currently use the same safe local fallback until their licensed model/runtime is installed and connected; selecting them never uploads anything. Put a visual target screenshot at `assets/reference.png` if you have one. `assets/opusclip_template.png` is an optional future template signal; the detector works without it.

## Settings and troubleshooting

Edit `config.yaml` to tune ROI, padding, confidence, mask thresholds, chunk size, CRF, preset, requested backend, or `video.output_codec`. Leave `video.output_codec: auto` and `processing.use_gpu: true` to prefer `h264_nvenc` on NVIDIA systems. Dynamic detection analyzes the entire video at `detection.dynamic_samples_per_second` (default 24); this prioritizes fast-moving watermark tracking at the cost of a longer initial analysis. `max_dynamic_samples` (default 7000) bounds this cost for long videos. Use lower CRF (e.g. 16) for larger/higher-quality H.264 files. If FFmpeg is missing, install it with the command above and restart the shell. If detection misses the mark, run test detection first, then manual selection. Normal runs start fresh; use `--resume` only to continue an interrupted job from `temp/<video>_job`.

## Layout

`src/detector.py` detects; `mask_generator.py` creates the pixel mask; `tracker.py` stabilizes it; `inpainting.py` provides the backend contract; `video_processor.py` orchestrates chunks; `ffmpeg_utils.py` probes/remuxes; `gpu.py`, `preview.py`, `gui.py`, and `utils.py` provide support. Model setup notes belong in `models/README.md`.
# Collecting a YOLO Dataset with Manual Dynamic Selection

Manual Dynamic Selection can capture the full original keyframes and YOLO labels for future detector training. Capture is enabled by default in `config.yaml` under `dataset_capture`; set `enabled: false` or `save_manual_frames: false` to disable it. Samples are written to `dataset/review/images`, `dataset/review/labels`, and review overlays to `dataset/review/preview`. Images are never cropped or resized. Labels use class `0` (`opusclip`) followed by normalized `x_center y_center width height`.

Review samples before promotion. Move all reviewed pairs with `python tools/promote_dataset_samples.py train`, or specify stems with `--sample`. Statistics are available with `python tools/dataset_stats.py`. Duplicate source-video/frame/box combinations are skipped and audited in `dataset/metadata.jsonl`.
