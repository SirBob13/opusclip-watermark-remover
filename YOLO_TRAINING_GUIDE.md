# OpusClip Watermark Detector Training Guide

This workflow trains a detector that finds the OpusClip watermark. It does not train an inpainting model. The remover can later use the detector's bounding boxes to build stable masks and pass them to the existing removal pipeline.

## 1. Build and review the source dataset

From PowerShell in the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m dataset_builder clips --config dataset_builder.yaml --output dataset_opus_ai --fresh
```

Review these outputs before training:

- `dataset_opus_ai/preview/`: boxes drawn over extracted frames.
- `dataset_opus_ai/reports/processing_report.html`: coverage and validation summary.
- `dataset_opus_ai/reports/label_validation.json`: invalid or missing labels.
- `dataset_opus_ai/csv/dataset_index.csv`: master sample index.

Automated labels are bootstrapping labels. Remove incorrect images and matching labels, or correct their YOLO text files, before treating model metrics as trustworthy.

Reject an incorrect sample by copying its ID from the preview filename:

```powershell
python -m dataset_builder.curate dataset_opus_ai reject "<sample_id>" --reason "False positive during visual review"
```

The current locally generated starter dataset contains 160 validated horizontal, top-left samples from 32 videos. It is suitable for a first horizontal-detector experiment, but it is not representative of vertical, moving, appearing/disappearing, or watermark-absent cases. Add and review those cases before training a detector intended to replace the complete automatic pipeline.

## 2. Export YOLO splits

```powershell
python -m dataset_builder.export_yolo dataset_opus_ai --output yolo_opus_ai --train 0.80 --val 0.15 --test 0.05
```

The exporter keeps all frames from the same video in one split. This prevents the model from being evaluated on near-identical frames from a training video.
It also clears previously exported split folders so rejected samples cannot remain in a rebuilt training dataset.

## 3. Recommended training environment

Google Colab with an NVIDIA GPU is the recommended first training environment. A local GTX 1660 Ti can train `yolo11n`, but Colab usually allows a larger image size and faster iteration. Keep the generated `yolo_opus_ai` folder in Google Drive or upload it to the Colab session.

Colab cells:

```python
!pip install -q "ultralytics>=8.3,<9"
from google.colab import drive
drive.mount('/content/drive')
```

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="/content/drive/MyDrive/opusclip/yolo_opus_ai/dataset.yaml",
    epochs=100,
    imgsz=960,
    batch=-1,
    device=0,
    workers=2,
    patience=20,
    project="/content/drive/MyDrive/opusclip/runs",
    name="yolo11n_opusclip",
    plots=True,
)
```

If the absolute `path` in `dataset.yaml` points to Windows, change it to the Colab dataset folder before training.

## 4. Local training

```powershell
pip install -r requirements-training.txt
python training/train_yolo.py --data yolo_opus_ai/dataset.yaml --device 0 --epochs 100 --imgsz 960
```

Use `--device cpu` only for a short smoke test. Production training on CPU is not practical.

## 5. Quality gates

Do not integrate a checkpoint into automatic removal until:

- Validation and test videos are independent from training videos.
- False positives on subtitles, faces, HUD text, and bright game objects are reviewed.
- Horizontal and vertical watermark examples are represented.
- Frames where the watermark is absent are included as negative examples with empty label files.
- Precision, recall, and visual predictions on unseen videos are acceptable.

The best checkpoint is normally written to `runs/watermark/yolo11n_opusclip/weights/best.pt` locally, or the corresponding Drive folder in Colab.
