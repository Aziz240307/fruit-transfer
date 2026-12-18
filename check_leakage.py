"""Look for near-duplicate images between train, val and test.

Each image becomes a 64-bit "difference hash": shrink to 9x8 gray pixels and store
whether each pixel is brighter than its left neighbour. Almost identical images
differ in only a few bits; 5 or fewer is treated as a duplicate.
"""
import csv

import numpy as np
from PIL import Image

FOLDERS = {"train": "data/GroceryStoreDataset/dataset", "val": "data/GroceryStoreDataset/dataset",
           "test": "test_set"}
LISTS = {"train": "splits/train.csv", "val": "splits/val.csv", "test": "test_set/labels.csv"}


def dhash(path):
    pixels = np.asarray(Image.open(path).convert("L").resize((9, 8)), dtype=int)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


hashes = {}
for split in LISTS:
    with open(LISTS[split], encoding="utf-8") as f:
        files = [row["file"] for row in csv.DictReader(f)]
    hashes[split] = (files, np.array([dhash(f"{FOLDERS[split]}/{name}") for name in files]))

for a, b in [("train", "val"), ("train", "test"), ("val", "test"), ("test", "test")]:
    distance = (hashes[a][1][:, None] != hashes[b][1][None]).sum(axis=2)
    if a == b:                                   # compare each test pair only once
        distance[np.tril_indices(len(distance))] = 64
    pairs = np.argwhere(distance <= 5)
    print(f"{a} vs {b}: smallest distance {distance.min()}, near-duplicates {len(pairs)}")
    for i, j in pairs[:10]:
        print("   ", hashes[a][0][i], hashes[b][0][j])
