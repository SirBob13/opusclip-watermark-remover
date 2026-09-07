"""Optional local YOLO adapter with explicit model selection."""
from pathlib import Path

from .detector import Detection
from .utils import AppError


class YoloDetector:
    def __init__(self, config):
        if not Path(config.model_path).is_file():
            raise AppError(f"YOLO weights not found: {config.model_path}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise AppError("YOLO requires the AI environment and requirements-training.txt") from exc
        self.model = YOLO(config.model_path)
        self.config = config

    def candidates(self, frame):
        result = self.model.predict(
            frame, conf=self.config.model_confidence, imgsz=self.config.model_imgsz,
            device=self.config.model_device, verbose=False, max_det=5,
        )[0]
        found = []
        for xyxy, confidence, class_id in zip(
            result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
        ):
            if int(class_id) != 0:
                continue
            x1, y1, x2, y2 = map(round, xyxy)
            if x2 > x1 and y2 > y1:
                found.append(Detection(x1, y1, x2, y2, confidence, 0,
                                       "vertical" if y2-y1 > x2-x1 else "horizontal"))
        return sorted(found, key=lambda box: box.confidence, reverse=True)
