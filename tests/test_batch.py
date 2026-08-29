from pathlib import Path
from src.batch import process_manual_batch
from src.config import AppConfig
from src.detector import Detection
from src.tracker import DetectionTrack

class FakeProcessor:
    def __init__(self, path, output, config):
        self.path=Path(path); self.config=config
    def detect(self, manual=False):
        assert manual
        return DetectionTrack.static(Detection(1,1,10,10,1,0))
    def write_preview(self, detection): pass
    def process(self, detection, progress_path=None):
        if self.path.name == "bad.mp4": raise RuntimeError("bad video")

def test_batch_continues_after_one_video_failure_and_reports_order(tmp_path):
    cfg=AppConfig(); cfg.dataset_capture.output_dir=str(tmp_path/"dataset")
    result=process_manual_batch([Path("one.mp4"),Path("bad.mp4"),Path("two.mp4")],cfg,processor_factory=FakeProcessor)
    assert [p.name for p in result["successful"]]==["one.mp4","two.mp4"]
    assert len(result["failed"])==1 and result["failed"][0][0].name=="bad.mp4"

def test_batch_duplicate_source_metadata_count_is_preserved(tmp_path):
    cfg=AppConfig(); cfg.dataset_capture.output_dir=str(tmp_path/"dataset")
    metadata=Path(cfg.dataset_capture.output_dir)/"metadata.jsonl"; metadata.parent.mkdir(parents=True)
    metadata.write_text('{"source_video":"one.mp4","frame_index":0}\n',encoding="utf-8")
    result=process_manual_batch([Path("one.mp4")],cfg,processor_factory=FakeProcessor)
    assert result["samples_added"] == 0
