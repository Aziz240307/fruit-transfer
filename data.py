"""Datasets and image transforms."""
import csv

import torch
from PIL import Image
from torchvision import transforms as T

from config import CLASSES, IMG_SIZE, MEAN, STD

to_model_input = [T.ToTensor(), T.Normalize(MEAN, STD)]

# Used for validation, test and the demo: no randomness
eval_transform = T.Compose([T.Resize(256), T.CenterCrop(IMG_SIZE), *to_model_input])

# Used for training
train_transforms = {
    "none": eval_transform,
    "basic": T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),    # random zoom and position
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.3, contrast=0.3),        # light changes, color is kept
        *to_model_input]),
    "strong_color": T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.8, hue=0.5),  # any color
        *to_model_input]),
}


class FruitDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, folder, transform):
        with open(csv_file, encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.folder = folder
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = Image.open(f"{self.folder}/{row['file']}").convert("RGB")
        return self.transform(image), CLASSES.index(row["label"])
