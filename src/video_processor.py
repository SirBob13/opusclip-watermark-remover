"""Chunked decode, local inpainting, resumable encode, and audio remux pipeline."""
from __future__ import annotations
import json, logging, time
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from .config import AppConfig
from .detector import Detection, WatermarkDetector
from .ffmpeg_utils import mux_audio, probe, require_ffmpeg
from .gpu import get_gpu_info
from .inpainting import select_backend
from .mask_generator import make_mask
from .preview import save_preview
from .tracker import DetectionTrack, MaskTracker
from .utils import AppError

class VideoProcessor:
    def __init__(self, input_path:Path, output_path:Path|None, config:AppConfig):
        self.input=input_path; self.config=config
        if not self.input.exists(): raise AppError(f"Input video does not exist: {self.input}")
        self.output=output_path or Path("output")/(self.input.stem+"_cleaned.mp4")
        self.cap=cv2.VideoCapture(str(self.input))
        if not self.cap.isOpened(): raise AppError("OpenCV could not open this video. It may be corrupted or use an unsupported codec.")
        self.width=int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)); self.height=int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); self.fps=self.cap.get(cv2.CAP_PROP_FPS) or 30.; self.frames=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.width or not self.height: raise AppError("The video has invalid dimensions.")
        info=probe(self.input); audio=any(s.get("codec_type")=="audio" for s in info.get("streams",[]))
        logging.info("Input=%s resolution=%sx%s fps=%s frames=%s audio=%s",self.input,self.width,self.height,self.fps,self.frames,audio)
        print(f"Input:\n  Resolution: {self.width}x{self.height}\n  FPS: {self.fps:.3g}\n  Duration: {self.frames/self.fps:.1f}s\n  Audio: {'Yes' if audio else 'No'}")
    def sample_frames(self, dynamic: bool = False)->list[tuple[int,np.ndarray]]:
        """Sample the full timeline, densely enough to follow a moving watermark."""
        if dynamic:
            desired = round((self.frames / self.fps) * self.config.detection.dynamic_samples_per_second)
            count = min(max(1, desired), self.config.detection.max_dynamic_samples, self.frames)
        else:
            count = min(self.config.detection.samples, max(1, self.frames))
        indices=np.unique(np.linspace(0,self.frames-1,count,dtype=int))
        if dynamic:
            print(f"Tracking watermark across the full video using {len(indices)} analysis frames...")
        sampled=[]
        for i in indices:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,frame=self.cap.read()
            if ok: sampled.append((int(i),frame))
        if not sampled: raise AppError("No readable frames were found in the video.")
        return sampled
    def detect(self, manual:bool=False)->DetectionTrack:
        if manual:
            return self._manual_track()
        samples=self.sample_frames(dynamic=True)
        detections, confidence=WatermarkDetector(self.config.detection).detect_dynamic(samples)
        if detections and confidence >= self.config.detection.confidence_threshold:
            print(f"Using dense automatic dynamic tracking ({confidence:.1%} confidence).")
            return DetectionTrack([(item.frame_index,[item]) for item in detections])
        # A user-approved manual path remains useful for difficult footage, but it
        # is intentionally a fallback: its sparse keyframes must not slow down a
        # high-confidence, dense automatic track.
        saved = self._load_saved_track()
        if saved:
            print("Automatic tracking was uncertain; using the saved manual dynamic profile as a fallback.")
            return saved
        if not detections: raise AppError("Automatic watermark detection failed. Try: python main.py --input video.mp4 --manual")
        raise AppError(f"Automatic watermark detection confidence was only {confidence:.1%}. Try: python main.py --input video.mp4 --manual")

    def _load_saved_track(self) -> DetectionTrack | None:
        """Load a trusted manual track only when it belongs to this exact input file."""
        path = Path("config.json")
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("source_video") != str(self.input.resolve()):
                return None
            keyframes = []
            for item in data["watermark_keyframes"]:
                index = round(float(item["progress"]) * max(self.frames - 1, 0))
                regions = [Detection(
                    round(region["x1"] * self.width), round(region["y1"] * self.height),
                    round(region["x2"] * self.width), round(region["y2"] * self.height), 1.0, index,
                ) for region in item["regions"]]
                if regions:
                    keyframes.append((index, regions))
            return DetectionTrack(keyframes) if keyframes else None
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            logging.warning("Ignoring an invalid saved manual watermark profile.")
            return None

    def _manual_track(self) -> DetectionTrack:
        """Collect multi-region selections across five time-spaced video keyframes."""
        positions = sorted(set(np.linspace(0, self.frames - 1, 9, dtype=int).tolist()))
        selected: list[tuple[int, list[Detection]]] = []
        print("Manual dynamic mode: drag a box, then press ENTER/SPACE to commit it and add another. Press ESC when that frame is complete.")
        for index in positions:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index); ok, frame = self.cap.read()
            if not ok: continue
            seconds = index / self.fps
            title = f"Watermark at {seconds:.1f}s — ENTER/SPACE commits box; ESC completes frame"
            rois = cv2.selectROIs(title, frame, showCrosshair=False, fromCenter=False)
            cv2.destroyWindow(title)
            boxes = [Detection(int(x), int(y), int(x+w), int(y+h), 1.0, index) for x, y, w, h in rois if w and h]
            if boxes: selected.append((index, boxes))
        cv2.destroyAllWindows()
        if not selected: raise AppError("No manual watermark regions were selected.")
        track = DetectionTrack(selected)
        serialized = [{"progress": idx/max(self.frames-1, 1), "time_seconds": idx/self.fps, "regions": [box.normalized(self.width,self.height) for box in boxes]} for idx, boxes in selected]
        Path("config.json").write_text(json.dumps({"source_video": str(self.input.resolve()), "watermark_keyframes": serialized}, indent=2), encoding="utf-8")
        return track

    def write_preview(self, track:DetectionTrack)->None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,track.frame_index); ok,frame=self.cap.read()
        if not ok: raise AppError("Could not read the preview frame.")
        mask=MaskTracker(track,self.config.detection.padding).mask_for(frame,track.frame_index)
        save_preview(frame,mask,Path("output/debug")); print("Preview saved in output/debug/ (original, mask, overlay).")
    def test_detection(self,manual:bool=False)->DetectionTrack:
        d=self.detect(manual); self.write_preview(d); return d
    def process(self,track:DetectionTrack, resume: bool = False)->Path:
        require_ffmpeg(); backend=select_backend(self.config.processing.backend); gpu=get_gpu_info()
        print(f"CUDA available: {gpu.available}\nGPU: {gpu.name}\nInpainting backend: {backend.name}")
        tracker=MaskTracker(track,self.config.detection.padding)
        job=Path("temp")/(self.input.stem+"_job"); job.mkdir(parents=True,exist_ok=True); raw=job/"video_noaudio.mp4"; state=job/"progress.json"
        # OpenCV VideoWriter cannot reliably append after interruption; checkpoints are chunk files.
        # A normal run is deliberately fresh so changed detection settings do not
        # accidentally re-mux old chunks. Resume is an explicit user choice.
        if not resume:
            for generated in job.glob("chunk_*.mp4"):
                generated.unlink(missing_ok=True)
            for generated in (raw, state, job / "concat.txt"):
                generated.unlink(missing_ok=True)
        start_chunk=0
        if resume and state.exists():
            try: start_chunk=json.loads(state.read_text()).get("next_chunk",0)
            except (OSError,json.JSONDecodeError): pass
        chunks=(self.frames+self.config.processing.chunk_size-1)//self.config.processing.chunk_size
        fourcc=cv2.VideoWriter_fourcc(*"mp4v"); started=time.perf_counter()
        for chunk in range(start_chunk,chunks):
            part=job/f"chunk_{chunk:06d}.mp4"
            writer=cv2.VideoWriter(str(part),fourcc,self.fps,(self.width,self.height))
            start_frame=chunk*self.config.processing.chunk_size
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
            for offset in tqdm(range(min(self.config.processing.chunk_size,self.frames-start_frame)),desc=f"Chunk {chunk+1}/{chunks}",unit="frame"):
                ok,frame=self.cap.read()
                if not ok: break
                writer.write(backend.inpaint(frame,tracker.mask_for(frame,start_frame+offset)))
            writer.release(); state.write_text(json.dumps({"next_chunk":chunk+1}),encoding="utf-8")
        # ffmpeg concat demuxer inputs need paths relative to list file, avoiding shell interpolation.
        listing=job/"concat.txt"; listing.write_text("".join(f"file '{(job/f'chunk_{i:06d}.mp4').resolve().as_posix()}'\n" for i in range(chunks)),encoding="utf-8")
        import subprocess
        ffmpeg=require_ffmpeg(); run=subprocess.run([ffmpeg,"-y","-f","concat","-safe","0","-i",str(listing),"-c","copy",str(raw)],capture_output=True,text=True)
        if run.returncode: raise AppError("Could not join processed chunks: "+run.stderr[-500:])
        mux_audio(raw,self.input,self.output,self.config.video.crf,self.config.video.preset)
        logging.info("Output=%s seconds=%.2f backend=%s",self.output,time.perf_counter()-started,backend.name)
        return self.output
    def benchmark(self,manual:bool=False)->None:
        d=self.detect(manual); start=time.perf_counter(); backend=select_backend(self.config.processing.backend)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,d.frame_index); ok,frame=self.cap.read()
        if not ok: raise AppError("Could not read benchmark frame.")
        mask=MaskTracker(d,self.config.detection.padding).mask_for(frame,d.frame_index); n=30
        for _ in range(n): backend.inpaint(frame,mask)
        elapsed=time.perf_counter()-start; rate=n/elapsed
        print(f"Resolution: {self.width}x{self.height}\nFPS: {self.fps:.3g}\nNumber of frames: {self.frames}\nBackend: {backend.name}\nGPU: {get_gpu_info().name}\nProcessing FPS: {rate:.2f}\nEstimated total time: {self.frames/rate:.1f}s")
