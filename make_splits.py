"""Build splits/train.csv and splits/val.csv from the public dataset.

train = official train + val lists, val = official test list.
The authors made the official test list from different grocery stores.
"""
import csv
import random
import subprocess
from pathlib import Path

from config import (CLASSES, DATASET_COMMIT, DATASET_FOLDER, DATASET_URL,
                    MAX_TRAIN_PER_CLASS, MAX_VAL_PER_CLASS)

ROOT = Path("data/GroceryStoreDataset")


def download():
    if not ROOT.exists():
        subprocess.run(["git", "clone", "-q", DATASET_URL, str(ROOT)], check=True)
        subprocess.run(["git", "-C", str(ROOT), "checkout", "-q", DATASET_COMMIT], check=True)


def read_list(name):
    with open(ROOT / "dataset" / f"{name}.txt") as f:
        return [line.split(",")[0] for line in f if line.strip()]


def write_split(name, paths, limit):
    rng = random.Random(0)                       # fixed seed: always the same images
    rows = []
    for cls in CLASSES:
        images = sorted(p for p in paths if p.split("/")[2] == DATASET_FOLDER[cls])
        if len(images) > limit:
            images = sorted(rng.sample(images, limit))
        rows += [[p, cls] for p in images]
        print(f"{name:6s}{cls:12s}{len(images)}")
    Path("splits").mkdir(exist_ok=True)
    with open(f"splits/{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label"])
        writer.writerows(rows)


if __name__ == "__main__":
    download()
    write_split("train", read_list("train") + read_list("val"), MAX_TRAIN_PER_CLASS)
    write_split("val", read_list("test"), MAX_VAL_PER_CLASS)
