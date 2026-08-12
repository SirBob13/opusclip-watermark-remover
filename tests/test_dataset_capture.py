import json
import numpy as np
from pathlib import Path
from src.config import DatasetCaptureConfig
from src.dataset_capture import DatasetCapture, normalize_box
from src.detector import Detection

def test_normalize_box_and_invalid():
    assert normalize_box(Detection(10,20,30,60,1),100,100)==(.2,.4,.2,.4)
    assert normalize_box(Detection(4,4,4,9,1),100,100) is None

def test_capture_full_frame_multiple_boxes_and_duplicate(tmp_path):
    c=DatasetCapture(DatasetCaptureConfig(output_dir=str(tmp_path)),Path("A video.mp4"),25)
    frame=np.zeros((100,200,3),np.uint8)
    boxes=[Detection(10,20,30,60,1),Detection(100,10,180,30,1)]
    assert c.capture(frame,12,boxes)==1
    assert c.capture(frame,12,boxes)==0
    image=list((tmp_path/"review"/"images").glob("*.jpg"))[0]
    label=list((tmp_path/"review"/"labels").glob("*.txt"))[0]
    assert __import__('cv2').imread(str(image)).shape[:2]==(100,200)
    assert len(label.read_text().splitlines())==2
    assert len((tmp_path/"metadata.jsonl").read_text().splitlines())==2

def test_capture_disabled_creates_nothing(tmp_path):
    c=DatasetCapture(DatasetCaptureConfig(enabled=False,output_dir=str(tmp_path)),Path("a.mp4"),30)
    assert c.capture(np.zeros((20,20,3),np.uint8),0,[Detection(1,1,4,4,1)])==0
    assert list(tmp_path.iterdir()) == []
