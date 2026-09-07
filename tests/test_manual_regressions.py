import json

import numpy as np
import cv2

from src.config import DetectionConfig, ProcessingConfig
import pytest
from src.detector import Detection
from src.mask_generator import make_mask
from src.video_processor import VideoProcessor
from src.inpainting import OpenCVBackend
from src.mask_generator import _keep_dominant_text_band
from src.tracker import DetectionTrack


def test_automatic_layout_switch_does_not_sweep_a_box_across_content():
    vertical = Detection(10, 10, 30, 110, 1, layout="vertical")
    horizontal = Detection(10, 10, 130, 35, 1, layout="horizontal")
    track = DetectionTrack([(0, [vertical]), (10, [horizontal])], interpolate_layout_changes=False)
    assert track.boxes_at(4) == [vertical]
    assert track.boxes_at(6) == [horizontal]


def test_text_band_keeps_taller_connected_logo_complete():
    mask = np.zeros((100, 320), np.uint8)
    cv2.circle(mask, (40, 42), 30, 255, 5)
    mask[35:65, 90:290] = 255
    filtered = _keep_dominant_text_band(mask)
    assert filtered[12, 40] == 255
    assert filtered[72, 40] == 255


def test_vertical_mask_keeps_separated_glyphs():
    image = np.zeros((200, 80, 3), np.uint8)
    for y in (30, 60, 90, 120, 150):
        image[y:y+12, 30:45] = 255
    mask = make_mask(image, Detection(25, 20, 50, 175, 1), DetectionConfig())
    assert all(mask[y+5, 35] > 0 for y in (30, 60, 90, 120, 150))
    assert mask[:, :20].sum() == 0


def test_saved_manual_absence_survives_reload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "video.mp4"
    data = {"source_video": str(video.resolve()), "watermark_keyframes": [
        {"progress": 0, "regions": [{"x1": .1, "y1": .1, "x2": .3, "y2": .2}]},
        {"progress": .5, "regions": []},
        {"progress": 1, "regions": []},
    ]}
    (tmp_path / "config.json").write_text(json.dumps(data))
    processor = object.__new__(VideoProcessor)
    processor.input, processor.frames, processor.width, processor.height = video, 101, 100, 100
    track = processor._load_saved_track()
    assert track.boxes_at(0)
    assert track.boxes_at(50) == []
    assert track.boxes_at(100) == []


@pytest.mark.parametrize("feather", [False, True])
def test_inpainting_preserves_every_unmasked_pixel(feather):
    rng = np.random.default_rng(8)
    frame = rng.integers(0, 255, (180, 240, 3), dtype=np.uint8)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[60:75, 50:85] = 255
    result = OpenCVBackend(ProcessingConfig(feather_edges=feather)).inpaint(frame, mask)
    assert np.array_equal(result[mask == 0], frame[mask == 0])
    assert not np.array_equal(result[mask > 0], frame[mask > 0])
