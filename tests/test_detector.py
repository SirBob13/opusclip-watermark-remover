import numpy as np
from src.config import DetectionConfig
from src.detector import WatermarkDetector

def test_detector_finds_horizontal_white_mark():
    frame=np.zeros((1000,600,3),np.uint8)
    frame[120:140,80:260]=255
    result=WatermarkDetector(DetectionConfig()).detect([(0,frame),(1,frame)])
    assert result is not None
    assert result.x1 < 120 and result.y1 < 150

def test_detector_rejects_right_side_vertical_false_positive():
    frame=np.zeros((1920,1080,3),np.uint8)
    frame[160:420,470:540]=255
    result=WatermarkDetector(DetectionConfig()).candidates(frame)
    assert result == []
