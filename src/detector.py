"""Temporal detector for horizontal OpusClip and vertical ``created with`` marks."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from .config import DetectionConfig

@dataclass
class Detection:
    x1: int; y1: int; x2: int; y2: int; confidence: float; frame_index: int = 0; layout: str = "unknown"
    def normalized(self, width:int, height:int)->dict[str,float]:
        return {"x1":self.x1/width,"y1":self.y1/height,"x2":self.x2/width,"y2":self.y2/height}
    def summary(self)->str:
        return f"Watermark detected.\nPosition: x={self.x1}-{self.x2}, y={self.y1}-{self.y2}\nConfidence: {self.confidence:.1%}"

class WatermarkDetector:
    """Detects white OpusClip layouts in both expected horizontal and vertical ROIs."""
    def __init__(self, config:DetectionConfig, template:Path=Path("assets/opusclip_template.png")):
        self.config=config
        self._template=cv2.imread(str(template),cv2.IMREAD_GRAYSCALE) if template.exists() else None
        vertical=Path("assets/opusclip_vertical_template.png")
        self._vertical_template=cv2.imread(str(vertical),cv2.IMREAD_GRAYSCALE) if vertical.exists() else self._template

    def candidates(self, frame:np.ndarray)->list[Detection]:
        c=self.config
        found=self._roi_candidates(frame,(c.roi_x1,c.roi_y1,c.roi_x2,c.roi_y2),vertical=False)
        # The screenshot's watermark lives on the left and extends far below the
        # original top strip, so this is intentionally a separate search region.
        found.extend(self._roi_candidates(frame,(c.vertical_roi_x1,c.vertical_roi_y1,c.vertical_roi_x2,c.vertical_roi_y2),vertical=True))
        return sorted(found,key=lambda d:d.confidence,reverse=True)

    def candidates_in_region(self, frame: np.ndarray, region: tuple[int, int, int, int]) -> list[Detection]:
        """Return all candidates in a pixel-space local tracking search region."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = region
        if x2 <= x1 or y2 <= y1:
            return []
        normalized = (x1 / w, y1 / h, x2 / w, y2 / h)
        # Try both layouts: a mark can rotate/animate while being tracked.
        found = self._roi_candidates(frame, normalized, vertical=False)
        found.extend(self._roi_candidates(frame, normalized, vertical=True))
        return sorted(found, key=lambda d: d.confidence, reverse=True)

    def _roi_candidates(self, frame:np.ndarray, region:tuple[float,float,float,float], vertical:bool)->list[Detection]:
        h,w=frame.shape[:2]; x1,y1,x2,y2=(int(region[0]*w),int(region[1]*h),int(region[2]*w),int(region[3]*h))
        roi=frame[y1:y2,x1:x2]
        if roi.size==0: return []
        hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
        binary=cv2.inRange(hsv,(0,0,175),(180,125,255))
        k=max(1,round(w/500))
        kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(k*3+1,k*13+1) if vertical else (k*13+1,k*3+1))
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((max(1,k),max(1,k)),np.uint8))
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        candidates=[]
        for contour in contours:
            x,y,bw,bh=cv2.boundingRect(contour); area=cv2.contourArea(contour)
            if bw<w*.012 or bh<h*.008 or bw>w*.42 or bh>h*.45 or area<12: continue
            global_x1, global_y1, global_x2, global_y2 = x+x1, y+y1, x+bw+x1, y+bh+y1
            ratio=bw/max(bh,1)
            if vertical:
                if ratio > .75 or bh < h*.08 or global_x1 > w*.25:
                    continue
            else:
                if ratio < 1.8 or bw < w*.09 or global_y1 > h*.24:
                    continue
            shape=max(0.,1-abs(ratio-(.22 if vertical else 5.0))/(0.75 if vertical else 8.0))
            location=1-(global_x1/max(w,1))*.25-(global_y1/max(h,1))*.12
            fill=min(1.,area/(bw*bh*.35))
            template=self._template_similarity(cv2.cvtColor(roi[y:y+bh,x:x+bw],cv2.COLOR_BGR2GRAY), self._vertical_template if vertical else self._template)
            score=.50*shape+.25*location+.15*fill+.10*template
            candidates.append(Detection(global_x1,global_y1,global_x2,global_y2,float(np.clip(score,0,1)),layout="vertical" if vertical else "horizontal"))
        return candidates

    def _template_similarity(self,candidate:np.ndarray, source:np.ndarray|None)->float:
        if source is None or candidate.size==0: return 0.
        template=cv2.resize(source,(candidate.shape[1],candidate.shape[0]),interpolation=cv2.INTER_AREA)
        return float(max(0.,cv2.matchTemplate(candidate,template,cv2.TM_CCOEFF_NORMED)[0,0]))

    def detect(self,sampled:list[tuple[int,np.ndarray]])->Detection|None:
        choices=[]
        for idx,frame in sampled:
            possible=self.candidates(frame)
            if possible: choices.append((idx,possible[0]))
        if not choices: return None
        boxes=np.array([[d.x1,d.y1,d.x2,d.y2] for _,d in choices]); median=np.median(boxes,axis=0)
        quality=float(np.mean([d.confidence for _,d in choices])); x1,y1,x2,y2=np.rint(median).astype(int)
        return Detection(x1,y1,x2,y2,quality,choices[len(choices)//2][0])

    def detect_dynamic(self,sampled:list[tuple[int,np.ndarray]])->tuple[list[Detection],float]:
        """Return the best candidate per sampled frame for a moving/rotating mark."""
        track=[]
        for idx,frame in sampled:
            possible=self.candidates(frame)
            if possible:
                item=possible[0]; item.frame_index=idx; track.append(item)
        return track,float(np.mean([item.confidence for item in track])) if track else 0.
