"""Sample original/cleaned video pairs into a watermark-region contact sheet."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.ffmpeg_utils import probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--cleaned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    captures = [cv2.VideoCapture(str(path)) for path in (args.original,args.cleaned)]
    if not all(cap.isOpened() for cap in captures):
        raise SystemExit("Cannot open both videos")
    sheet = np.zeros((1080, 1440, 3), np.uint8)
    info = [{"frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "fps": cap.get(cv2.CAP_PROP_FPS),
             "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
            for cap in captures]
    try:
        for i, index in enumerate(np.linspace(0,min(item["frames"] for item in info)-1,12,dtype=int)):
            tiles = []
            for cap in captures:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Unreadable frame {index}")
                h,w = frame.shape[:2]
                crop = frame[int(h*.10):int(h*.34), int(w*.06):int(w*.55)]
                tiles.append(cv2.resize(crop,(180,320)))
            pair = np.concatenate(tiles,axis=1)
            x,y = (i%4)*360,(i//4)*360
            sheet[y:y+320,x:x+360] = pair
            cv2.putText(sheet,f'{index/info[0]["fps"]:.2f}s  source | cleaned',(x+4,y+343),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    finally:
        for cap in captures:
            cap.release()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cv2.imencode(".jpg",sheet)[1].tofile(args.output)
    report = {"original": info[0], "cleaned": info[1],
              "streams": {"original": probe(args.original), "cleaned": probe(args.cleaned)}}
    args.output.with_suffix(".json").write_text(json.dumps(report,indent=2))
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
