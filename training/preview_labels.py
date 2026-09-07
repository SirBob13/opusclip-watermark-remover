"""Create paginated contact sheets of YOLO boxes for visual label review."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    for start in range(0, len(files), 24):
        sheet = Image.new("RGB", (1200, 1200), "#202020")
        for offset, path in enumerate(files[start:start+24]):
            image = Image.open(path).convert("RGB")
            draw = ImageDraw.Draw(image)
            for row in (args.labels / (path.stem + ".txt")).read_text().splitlines():
                _, x, y, w, h = map(float, row.split())
                draw.rectangle(((x-w/2)*image.width, (y-h/2)*image.height,
                                (x+w/2)*image.width, (y+h/2)*image.height), outline="red", width=5)
            image.thumbnail((198, 260))
            x, y = (offset % 6)*200, (offset//6)*300
            sheet.paste(image, (x, y))
            ImageDraw.Draw(sheet).text((x+3, y+265), f"{start+offset}: {path.stem[:23]}", fill="white")
        sheet.save(args.output / f"page_{start//24:03}.jpg")


if __name__ == "__main__":
    main()
