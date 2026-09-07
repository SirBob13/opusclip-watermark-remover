"""Chunked decode, local inpainting, resumable encode, and audio remux pipeline."""
from __future__ import annotations
import json, logging, time
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from .config import AppConfig
from .dataset_capture import DatasetCapture
from .detector import Detection, WatermarkDetector
from .ffmpeg_utils import mux_audio, probe, require_ffmpeg, resolve_video_encoder
from .gpu import get_gpu_info
from .inpainting import select_backend
from .mask_generator import make_mask
from .preview import save_preview
from .tracker import DetectionTrack, DynamicWatermarkTracker, MaskTracker
from .utils import AppError

class VideoProcessor:
    def __init__(self, input_path:Path, output_path:Path|None, config:AppConfig):
        self.input=input_path; self.config=config
        self._tracking_mode = "manual"
        if not self.input.exists(): raise AppError(f"Input video does not exist: {self.input}")
        self.output=output_path or Path("output")/(self.input.stem+"_cleaned.mp4")
        self.cap=cv2.VideoCapture(str(self.input))
        if not self.cap.isOpened(): raise AppError("OpenCV could not open this video. It may be corrupted or use an unsupported codec.")
        self.width=int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)); self.height=int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); self.fps=self.cap.get(cv2.CAP_PROP_FPS) or 30.; self.frames=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.dataset_capture = DatasetCapture(config.dataset_capture, self.input, self.fps)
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
    def detect(self, manual:bool=False, progress_path: Path | None = None)->DetectionTrack:
        if manual:
            self._tracking_mode = "manual"
            return self._manual_track()
        if self.config.detection.model_path:
            from .yolo_detector import YoloDetector
            detector = YoloDetector(self.config.detection)
        else:
            detector = WatermarkDetector(self.config.detection)
        timeline = self._automatic_timeline_track(detector, progress_path)
        if timeline:
            self._tracking_mode = "sampled_auto"
            detections = sum(1 for _, boxes in timeline.keyframes if boxes)
            print(f"Using automatic timeline tracking with {detections} detected keyframes.")
            return timeline
        # A user-approved manual path remains useful for difficult footage, but it
        # is intentionally a fallback: its sparse keyframes must not slow down a
        # high-confidence, dense automatic track.
        saved = self._load_saved_track()
        if saved:
            self._tracking_mode = "manual"
            print("Automatic tracking was uncertain; using the saved manual dynamic profile as a fallback.")
            return saved
        raise AppError("Automatic watermark detection failed. Try: python main.py --input video.mp4 --manual")

    def _automatic_timeline_track(self, detector: WatermarkDetector, progress_path: Path | None = None) -> DetectionTrack | None:
        """Scan the whole timeline and build active/inactive automatic keyframes."""
        c = self.config.detection
        duration = self.frames / max(self.fps, 1)
        count = max(1, min(self.frames, c.auto_track_max_samples, round(duration * c.auto_track_samples_per_second)))
        indices = np.unique(np.linspace(0, self.frames - 1, count, dtype=int))
        print(f"Automatic scan: checking {len(indices)} timeline frames...")
        detections: list[Detection] = []
        for sample_number, index in enumerate(indices, 1):
            self._write_progress(progress_path, "detecting", sample_number-1, len(indices), "Scanning watermark timeline")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)); ok, frame = self.cap.read()
            if not ok:
                continue
            candidates = detector.candidates(frame)
            threshold = c.model_confidence if c.model_path else c.auto_track_min_confidence
            if candidates and candidates[0].confidence >= threshold:
                item = candidates[0]
                item.frame_index = int(index)
                detections.append(item)
        self._write_progress(progress_path, "detecting", len(indices), len(indices), "Watermark scan complete")
        if not detections:
            return None
        max_gap = max(1, round(c.auto_track_max_gap_seconds * self.fps))
        min_segment_frames = max(1, round(c.auto_track_min_segment_seconds * self.fps))
        segments: list[list[Detection]] = []
        current = [detections[0]]
        for detection in detections[1:]:
            if detection.frame_index - current[-1].frame_index <= max_gap:
                current.append(detection)
            else:
                segments.append(current)
                current = [detection]
        segments.append(current)
        usable = [segment for segment in segments if segment[-1].frame_index - segment[0].frame_index >= min_segment_frames or len(segment) >= 2]
        if not usable:
            return None
        sample_margin = max(1, round(self.fps / max(c.auto_track_samples_per_second, 1) / 2))
        preroll = max(sample_margin, round(c.auto_track_preroll_seconds * self.fps))
        postroll = max(sample_margin, round(c.auto_track_postroll_seconds * self.fps))
        keyframes: dict[int, list[Detection]] = {0: [], max(self.frames - 1, 0): []}
        for segment_number, segment in enumerate(usable):
            start = max(0, segment[0].frame_index - preroll)
            end = min(max(self.frames - 1, 0), segment[-1].frame_index + postroll)
            intro_limit = round(c.auto_track_intro_max_detection_seconds * self.fps)
            if (segment_number == 0 and c.auto_track_intro_prediction
                    and segment[0].layout == "vertical" and segment[0].frame_index <= intro_limit):
                start = min(start, max(0, round(c.auto_track_intro_start_seconds * self.fps)))
            # Activate the first/last known layout through the scan uncertainty
            # window. Content-aware masking leaves genuinely clean frames alone.
            first = segment[0]
            last = segment[-1]
            if start > 0:
                keyframes.setdefault(start - 1, [])
            keyframes[start] = [Detection(first.x1, first.y1, first.x2, first.y2,
                                           first.confidence, start, first.layout)]
            for item in segment:
                keyframes[item.frame_index] = [item]
            keyframes[end] = [Detection(last.x1, last.y1, last.x2, last.y2,
                                        last.confidence, end, last.layout)]
            if end < self.frames - 1:
                keyframes.setdefault(end + 1, [])
        return DetectionTrack(sorted(keyframes.items(), key=lambda item: item[0]), interpolate_layout_changes=False)

    def _initial_detection(self, detector: WatermarkDetector) -> Detection | None:
        """Find the first reliable watermark in a short initial sequential window."""
        limit = min(self.frames, max(1, self.config.detection.initial_detection_frames))
        stride = max(1, round(self.fps / 8))
        best: Detection | None = None
        for index in range(0, limit, stride):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index); ok, frame = self.cap.read()
            if not ok:
                continue
            candidates = detector.candidates(frame)
            if candidates and candidates[0].confidence >= self.config.detection.confidence_threshold:
                candidates[0].frame_index = index
                return candidates[0]
            if candidates and (best is None or candidates[0].confidence > best.confidence):
                best = candidates[0]
                best.frame_index = index
        return best if best and best.confidence >= self.config.detection.confidence_threshold else None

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
                keyframes.append((index, regions))
            return DetectionTrack(keyframes) if any(boxes for _, boxes in keyframes) else None
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            logging.warning("Ignoring an invalid saved manual watermark profile.")
            return None

    def _manual_track(self) -> DetectionTrack:
        """Collect multi-region selections across time-spaced and detected transition frames."""
        positions = self._manual_selection_positions()
        selected: list[tuple[int, list[Detection]]] = []
        print(f"Manual review frames: {len(positions)}. Press ESC on frames where the watermark is not visible.")
        print("Manual dynamic mode: drag a box, then press ENTER/SPACE to commit it and add another. Press ESC when that frame is complete.")
        for index in positions:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index); ok, frame = self.cap.read()
            if not ok: continue
            seconds = index / self.fps
            title = f"Watermark at {seconds:.1f}s - ENTER/SPACE commits box; ESC completes frame"
            display = self._manual_selection_frame(frame)
            rois = cv2.selectROIs(title, display, showCrosshair=False, fromCenter=False)
            cv2.destroyWindow(title)
            boxes = [Detection(int(x), int(y), int(x+w), int(y+h), 1.0, index) for x, y, w, h in rois if w and h]
            selected.append((index, boxes))
            if boxes:
                self.dataset_capture.capture(frame, index, boxes)
        cv2.destroyAllWindows()
        if not any(boxes for _, boxes in selected): raise AppError("No manual watermark regions were selected.")
        track = DetectionTrack(selected)
        serialized = [{"progress": idx/max(self.frames-1, 1), "time_seconds": idx/self.fps, "regions": [box.normalized(self.width,self.height) for box in boxes]} for idx, boxes in selected]
        Path("config.json").write_text(json.dumps({"source_video": str(self.input.resolve()), "watermark_keyframes": serialized}, indent=2), encoding="utf-8")
        return track

    def _manual_selection_frame(self, frame: np.ndarray) -> np.ndarray:
        """Draw non-destructive detector hints on the frame shown in manual mode."""
        display = frame.copy()
        for candidate in WatermarkDetector(self.config.detection).candidates(frame)[:3]:
            if candidate.confidence < self.config.detection.manual_candidate_confidence:
                continue
            cv2.rectangle(display, (candidate.x1, candidate.y1), (candidate.x2, candidate.y2), (0, 255, 0), 2)
            cv2.putText(
                display,
                f"{candidate.confidence:.0%}",
                (candidate.x1, max(18, candidate.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                .55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        return display

    def _manual_selection_positions(self) -> list[int]:
        """Use uniform coverage plus detector hits so manual mode sees short-lived logo layouts."""
        c = self.config.detection
        uniform_count = max(2, min(self.frames, c.manual_keyframes))
        positions = set(np.linspace(0, self.frames - 1, uniform_count, dtype=int).tolist())
        detector = WatermarkDetector(c)
        duration = self.frames / max(self.fps, 1)
        sample_count = max(1, min(self.frames, round(duration * c.manual_candidate_samples_per_second)))
        candidates: list[int] = []
        for index in np.unique(np.linspace(0, self.frames - 1, sample_count, dtype=int)):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)); ok, frame = self.cap.read()
            if not ok:
                continue
            found = detector.candidates(frame)
            if found and found[0].confidence >= c.manual_candidate_confidence:
                candidates.append(int(index))
        if candidates:
            min_gap = max(1, round(self.fps * .35))
            for index in candidates:
                if not any(abs(item - index) <= min_gap for item in positions):
                    positions.add(index)
                if len(positions) >= uniform_count + c.manual_max_candidate_frames:
                    break
        return sorted(positions)

    def write_preview(self, track:DetectionTrack)->None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,track.frame_index); ok,frame=self.cap.read()
        if not ok: raise AppError("Could not read the preview frame.")
        mask=MaskTracker(track,self.config.detection).mask_for(frame,track.frame_index)
        save_preview(frame,mask,Path("output/debug")); print("Preview saved in output/debug/ (original, mask, overlay).")
    def test_detection(self,manual:bool=False)->DetectionTrack:
        d=self.detect(manual); self.write_preview(d)
        if self._tracking_mode == "dynamic":
            self._debug_dynamic_tracking(d)
        return d

    def _make_dynamic_tracker(self, track: DetectionTrack) -> DynamicWatermarkTracker:
        initial = track.boxes_at(track.frame_index)[0]
        return DynamicWatermarkTracker(initial, WatermarkDetector(self.config.detection), self.config.tracking, (self.height, self.width))

    def _debug_dynamic_tracking(self, track: DetectionTrack) -> None:
        """Save sparse temporal diagnostics without creating a debug image per frame."""
        directory = Path("output/debug/tracking"); directory.mkdir(parents=True, exist_ok=True)
        tracker = self._make_dynamic_tracker(track)
        interval = max(1, self.config.tracking.debug_interval_frames)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for index in range(self.frames):
            ok, frame = self.cap.read()
            if not ok: break
            box = tracker.update(frame, index)
            if index % interval != 0 and index != self.frames - 1:
                continue
            debug = frame.copy()
            if tracker.last_search_roi:
                x1,y1,x2,y2=tracker.last_search_roi; cv2.rectangle(debug,(x1,y1),(x2,y2),(0,255,0),2)
            if tracker.last_expanded_roi:
                x1,y1,x2,y2=tracker.last_expanded_roi; cv2.rectangle(debug,(x1,y1),(x2,y2),(0,255,255),2)
            if tracker.last_predicted:
                p=tracker.last_predicted; cv2.rectangle(debug,(p.x1,p.y1),(p.x2,p.y2),(255,0,0),2)
            if box:
                cv2.rectangle(debug,(box.x1,box.y1),(box.x2,box.y2),(0,0,255),2)
            text=f"Frame: {index}  State: {tracker.state.value}  Confidence: {tracker.confidence:.2f}  Vy: {tracker.velocity_y:.2f}  Lost: {tracker.lost_frames}"
            cv2.putText(debug,text,(20,40),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)
            cv2.putText(debug,text,(20,40),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1,cv2.LINE_AA)
            cv2.imwrite(str(directory/f"frame_{index:04d}.jpg"),debug)
    def process(self,track:DetectionTrack, resume: bool = False, progress_path: Path | None = None)->Path:
        require_ffmpeg(); backend=select_backend(self.config.processing.backend, self.config.processing); gpu=get_gpu_info()
        encoder = resolve_video_encoder(self.config.video.output_codec, self.config.processing.use_gpu and gpu.available)
        print(f"GPU available: {gpu.available}\nGPU: {gpu.name}\nInpainting backend: {backend.name}\nFinal encoder: {encoder}")
        tracker=MaskTracker(track,self.config.detection)
        dynamic_tracker = self._make_dynamic_tracker(track) if self._tracking_mode == "dynamic" and self.config.tracking.enabled else None
        lossless = self.config.processing.lossless_intermediates
        extension, chunk_codec = ("mkv", "FFV1") if lossless else ("mp4", "mp4v")
        job=Path("temp")/(self.input.stem+"_job"); job.mkdir(parents=True,exist_ok=True); raw=job/f"video_noaudio.{extension}"; state=job/"progress.json"
        # OpenCV VideoWriter cannot reliably append after interruption; checkpoints are chunk files.
        # A normal run is deliberately fresh so changed detection settings do not
        # accidentally re-mux old chunks. Resume is an explicit user choice.
        if not resume:
            for suffix in ("mp4", "mkv"):
                for generated in job.glob(f"chunk_*.{suffix}"):
                    generated.unlink(missing_ok=True)
            for generated in (raw, state, job / "concat.txt"):
                generated.unlink(missing_ok=True)
        start_chunk=0
        if resume and state.exists():
            try:
                checkpoint = json.loads(state.read_text())
                if checkpoint.get("chunk_codec", "mp4v") != chunk_codec:
                    raise AppError("Intermediate codec changed. Restart without --resume.")
                start_chunk = checkpoint.get("next_chunk", 0)
            except (OSError,json.JSONDecodeError): pass
        if dynamic_tracker and start_chunk:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for index in range(start_chunk * self.config.processing.chunk_size):
                ok, frame = self.cap.read()
                if not ok: break
                dynamic_tracker.update(frame, index)
        chunks=(self.frames+self.config.processing.chunk_size-1)//self.config.processing.chunk_size
        fourcc=cv2.VideoWriter_fourcc(*chunk_codec); started=time.perf_counter()
        self._write_progress(progress_path, "rendering", start_chunk*self.config.processing.chunk_size, self.frames, "Starting render")
        for chunk in range(start_chunk,chunks):
            part=job/f"chunk_{chunk:06d}.{extension}"
            writer=cv2.VideoWriter(str(part),fourcc,self.fps,(self.width,self.height))
            if not writer.isOpened():
                raise AppError(f"Could not open {chunk_codec} intermediate writer: {part}")
            start_frame=chunk*self.config.processing.chunk_size
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
            total_in_chunk = min(self.config.processing.chunk_size,self.frames-start_frame)
            for offset in tqdm(range(total_in_chunk),desc=f"Chunk {chunk+1}/{chunks}",unit="frame"):
                ok,frame=self.cap.read()
                if not ok: break
                frame_index = start_frame + offset
                if dynamic_tracker:
                    box = dynamic_tracker.update(frame, frame_index)
                    mask = make_mask(frame, box, self.config.detection) if box else np.zeros(frame.shape[:2], np.uint8)
                else:
                    mask = tracker.mask_for(frame, frame_index)
                writer.write(backend.inpaint(frame, mask))
                if offset == 0 or offset == total_in_chunk - 1 or frame_index % 10 == 0:
                    self._write_progress(progress_path, "rendering", min(frame_index + 1, self.frames), self.frames, f"Rendering chunk {chunk+1}/{chunks}")
            writer.release(); state.write_text(json.dumps({"next_chunk":chunk+1, "chunk_codec": chunk_codec}),encoding="utf-8")
        # Keep concat entries relative to this file so apostrophes or symbols in
        # the parent video/job name cannot break FFmpeg's concat parser.
        listing=job/"concat.txt"; listing.write_text("".join(f"file 'chunk_{i:06d}.{extension}'\n" for i in range(chunks)),encoding="utf-8")
        import subprocess
        self._write_progress(progress_path, "joining", self.frames, self.frames, "Joining processed chunks")
        ffmpeg=require_ffmpeg(); run=subprocess.run([ffmpeg,"-y","-f","concat","-safe","0","-i",str(listing),"-c","copy",str(raw)],capture_output=True,text=True)
        if run.returncode: raise AppError("Could not join processed chunks: "+run.stderr[-500:])
        self._write_progress(progress_path, "muxing", self.frames, self.frames, "Encoding final output")
        mux_audio(raw,self.input,self.output,self.config.video.crf,self.config.video.preset,encoder)
        self._write_progress(progress_path, "done", self.frames, self.frames, f"Done: {self.output}")
        logging.info("Output=%s seconds=%.2f backend=%s",self.output,time.perf_counter()-started,backend.name)
        return self.output

    @staticmethod
    def _write_progress(path: Path | None, stage: str, current: int, total: int, message: str) -> None:
        if not path:
            return
        total=max(1,total); current=max(0,min(current,total))
        payload={"stage":stage,"current":current,"total":total,"percent":round(current*100/total,2),"message":message}
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(payload),encoding="utf-8")
        except OSError:
            logging.debug("Could not write progress file: %s", path)
    def benchmark(self,manual:bool=False)->None:
        d=self.detect(manual); start=time.perf_counter(); backend=select_backend(self.config.processing.backend, self.config.processing)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,d.frame_index); ok,frame=self.cap.read()
        if not ok: raise AppError("Could not read benchmark frame.")
        mask=MaskTracker(d,self.config.detection).mask_for(frame,d.frame_index); n=30
        for _ in range(n): backend.inpaint(frame,mask)
        elapsed=time.perf_counter()-start; rate=n/elapsed
        print(f"Resolution: {self.width}x{self.height}\nFPS: {self.fps:.3g}\nNumber of frames: {self.frames}\nBackend: {backend.name}\nGPU: {get_gpu_info().name}\nProcessing FPS: {rate:.2f}\nEstimated total time: {self.frames/rate:.1f}s")
