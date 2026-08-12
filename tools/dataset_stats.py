"""Print summary statistics for a BobErase YOLO dataset."""
from pathlib import Path
import argparse

def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset",type=Path,default=Path("dataset")); args=p.parse_args(); root=args.dataset
    print("BobErase Dataset Statistics")
    total=boxes=0; widths=[]; heights=[]; sources=set()
    for split in ("train","val","test","review"):
        label_dir=root/"review"/"labels" if split=="review" else root/"labels"/split
        count=0
        for path in label_dir.glob("*.txt") if label_dir.exists() else []:
            count+=1
            for line in path.read_text(encoding="utf-8").splitlines():
                parts=line.split()
                if len(parts)==5:
                    boxes+=1; widths.append(float(parts[3])); heights.append(float(parts[4]))
        total+=count; print(f"{split.title()}: {count}")
    metadata=root/"metadata.jsonl"
    if metadata.exists():
        import json
        for line in metadata.read_text(encoding="utf-8").splitlines():
            try: sources.add(json.loads(line).get("source_video",""))
            except json.JSONDecodeError: pass
    print(f"\nTotal images: {total}\nTotal watermark boxes: {boxes}")
    print(f"Average box width: {sum(widths)/len(widths):.4f}" if widths else "Average box width: 0")
    print(f"Average box height: {sum(heights)/len(heights):.4f}" if heights else "Average box height: 0")
    print(f"Source videos: {len([s for s in sources if s])}")
if __name__ == "__main__": main()
