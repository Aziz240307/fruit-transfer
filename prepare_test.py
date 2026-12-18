"""Turn the original phone photos into the published test set.

Input:  a folder with 6 sub-folders (mandarin, orange, ...) of original photos.
        Photos may also be in mandarin/pile and mandarin/hand sub-folders.
Output: test_set/<class>/<class>_001.jpg, test_set/labels.csv and test_set/excluded.csv

The originals are only read, never changed. The copies have no metadata, so no GPS.
Run once, BEFORE training:  python prepare_test.py --src "path/to/photos"
"""
import argparse
import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageOps, ImageStat

from config import CLASSES

try:                                    # iPhone photos are often .heic
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

MIN_BRIGHTNESS = 15      # average gray level, 0 = black, 255 = white
EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


def taken_at(img):
    """Date and time of the shot from the photo metadata (empty if missing)."""
    exif = img.getexif()
    return exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132) or ""


def brightness(img):
    return ImageStat.Stat(img.convert("L")).mean[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", default="test_set")
    args = parser.parse_args()
    src, out = Path(args.src), Path(args.out)
    if (out / "labels.csv").exists():
        raise SystemExit("The test set already exists. It must not change after training starts.")

    rows, excluded, seen, no_date = [], [], {}, 0
    for cls in CLASSES:
        if not (src / cls).is_dir():
            raise SystemExit(f"Folder not found: {src / cls}")
        files = sorted(p for p in (src / cls).rglob("*") if p.is_file())
        (out / cls).mkdir(parents=True, exist_ok=True)
        number = 0
        for path in files:
            if path.suffix.lower() not in EXTENSIONS:      # for example raw .dng files
                excluded.append([cls, path.name, f"format {path.suffix.lower()}"])
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                excluded.append([cls, path.name, f"same file as {seen[digest].name}"])
                continue
            seen[digest] = path
            img = Image.open(path)
            date = str(taken_at(img)).strip("\x00 ")
            # Apply the phone rotation, then make a clean RGB copy
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((1024, 1024))
            clean = Image.new("RGB", img.size)   # new image = no metadata at all
            clean.paste(img)
            if brightness(clean) < MIN_BRIGHTNESS:         # almost black: nobody can check the label
                excluded.append([cls, path.name, f"almost black, brightness {brightness(clean):.1f}"])
                continue
            number += 1
            no_date += date == ""
            name = f"{cls}_{number:03d}.jpg"
            clean.save(out / cls / name, quality=90)
            place = path.parent.name if path.parent != src / cls else ""
            rows.append([f"{cls}/{name}", cls, place, date, path.name, digest])
        print(f"{cls:12s} {number} photos")

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "place", "taken_at", "original_name", "original_sha256"])
        writer.writerows(rows)
    with open(out / "excluded.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "original_name", "reason"])
        writer.writerows(excluded)
    print("not used:")
    for row in excluded:
        print("   ", *row)
    print(f"total: {len(rows)} photos (minimum is 150), without a date: {no_date}")
    if len(rows) < 150:
        print("WARNING: fewer than 150 photos!")


if __name__ == "__main__":
    main()
