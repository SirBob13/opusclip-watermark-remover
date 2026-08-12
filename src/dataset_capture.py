"""Capture full-frame YOLO samples from explicit manual keyframes."""
from __future__ import annotations
import hashlib, json, logging, re
from pathlib import Path
from typing import Iterable
import cv2
import numpy as np
from .config import DatasetCaptureConfig
from .detector import Detection

def normalize_box(box: Detection, width: int, height: int):
    x1, y1 = max(0, min(width, int(box.x1))), max(0, min(height, int(box.y1)))
    x2, y2 = max(0, min(width, int(box.x2))), max(0, min(height, int(box.y2)))
    if width <= 0 or height <= 0 or x2 <= x1 or y2 <= y1: return None
    return ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)

def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(value).stem).strip("_.") or "video"

class DatasetCapture:
    def __init__(self, config: DatasetCaptureConfig, source_video: Path, fps: float):
        self.config, self.source_video, self.fps = config, source_video, fps
        self.root = Path(config.output_dir); self.metadata_path = self.root / "metadata.jsonl"
        self.rows = self._read_rows()
        if config.enabled and config.save_manual_frames: self.ensure_layout()

    def ensure_layout(self):
        for split in ("train", "val", "test"):
            (self.root/"images"/split).mkdir(parents=True, exist_ok=True)
            (self.root/"labels"/split).mkdir(parents=True, exist_ok=True)
        for path in (self.root/"review"/"images", self.root/"review"/"labels", self.root/"review"/"preview"):
            path.mkdir(parents=True, exist_ok=True)
        data = self.root/"data.yaml"
        if not data.exists(): data.write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: opusclip\n", encoding="utf-8")

    def _read_rows(self):
        if not self.metadata_path.exists(): return []
        rows=[]
        for line in self.metadata_path.read_text(encoding="utf-8").splitlines():
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: logging.warning("Ignoring invalid dataset metadata line.")
        return rows

    def capture(self, frame: np.ndarray, frame_index: int, boxes: Iterable[Detection]) -> int:
        if not (self.config.enabled and self.config.save_manual_frames) or frame is None or frame.size == 0: return 0
        h,w=frame.shape[:2]; valid=[]
        for box in boxes:
            values=normalize_box(box,w,h)
            if values is None: logging.warning("Skipping invalid dataset box at frame %s", frame_index)
            else: valid.append((box,values))
        if not valid: return 0
        source=str(self.source_video.resolve()); existing={(r.get("source_video"),r.get("frame_index"),tuple(round(v,6) for v in r.get("bbox_normalized",[]))) for r in self.rows}
        fresh=[item for item in valid if (source,frame_index,tuple(round(v,6) for v in item[1])) not in existing]
        if not fresh: return 0
        token=hashlib.sha1(f"{source}|{frame_index}".encode()).hexdigest()[:10]; stem=f"{sanitize_name(self.source_video.name)}_{frame_index:06d}_{token}"
        split=self.config.split if self.config.split in {"train","val","test","review"} else "review"
        image_dir=self.root/"review"/"images" if split=="review" else self.root/"images"/split
        label_dir=self.root/"review"/"labels" if split=="review" else self.root/"labels"/split
        image_dir.mkdir(parents=True,exist_ok=True); label_dir.mkdir(parents=True,exist_ok=True)
        image_path,label_path=image_dir/f"{stem}.jpg",label_dir/f"{stem}.txt"
        if not cv2.imwrite(str(image_path),frame,[cv2.IMWRITE_JPEG_QUALITY,98]): return 0
        label_path.write_text("".join(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for _,(cx,cy,bw,bh) in fresh),encoding="utf-8")
        preview=frame.copy()
        for box,_ in fresh: cv2.rectangle(preview,(max(0,box.x1),max(0,box.y1)),(min(w,box.x2),min(h,box.y2)),(0,0,255),3)
        cv2.imwrite(str(self.root/"review"/"preview"/f"{stem}.jpg"),preview,[cv2.IMWRITE_JPEG_QUALITY,95])
        image_rel=image_path.relative_to(self.root).as_posix(); label_rel=label_path.relative_to(self.root).as_posix()
        with self.metadata_path.open("a",encoding="utf-8") as handle:
            for box,values in fresh:
                row={"image":image_rel,"label":label_rel,"source_video":source,"frame_index":frame_index,"frame_time_seconds":frame_index/self.fps,"bbox_pixel":[box.x1,box.y1,box.x2,box.y2],"bbox_normalized":list(values),"class":"opusclip","source":"manual"}
                handle.write(json.dumps(row)+"\n"); self.rows.append(row)
        return 1
