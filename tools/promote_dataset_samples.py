"""Move reviewed image/label pairs into train, val, or test."""
from pathlib import Path
import argparse, shutil
def main():
    p=argparse.ArgumentParser(); p.add_argument("split",choices=("train","val","test")); p.add_argument("--dataset",type=Path,default=Path("dataset")); p.add_argument("--sample",nargs="*",help="sample stems; omit to promote all review samples"); a=p.parse_args(); root=a.dataset; names=set(a.sample or [x.stem for x in (root/"review"/"images").glob("*.jpg")]); moved=0
    for stem in names:
        image=root/"review"/"images"/f"{stem}.jpg"; label=root/"review"/"labels"/f"{stem}.txt"
        if not image.exists() or not label.exists(): print(f"Skipping missing pair: {stem}"); continue
        (root/"images"/a.split).mkdir(parents=True,exist_ok=True); (root/"labels"/a.split).mkdir(parents=True,exist_ok=True)
        shutil.move(str(image),str(root/"images"/a.split/image.name)); shutil.move(str(label),str(root/"labels"/a.split/label.name)); moved+=1
    print(f"Promoted {moved} sample(s) to {a.split}.")
if __name__ == "__main__": main()
