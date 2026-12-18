"""Predict one new photo:  python predict.py photo.jpg"""
import sys

import torch
from PIL import Image, ImageOps

from config import CLASSES
from data import eval_transform
from models import build_model


def load_model(weights="weights/finetune_seed0.pt"):
    model = build_model("resnet18", pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.eval()


@torch.no_grad()
def predict(model, path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    probs = model(eval_transform(image).unsqueeze(0)).softmax(dim=1)[0].tolist()
    return sorted(zip(CLASSES, probs), key=lambda pair: -pair[1])


if __name__ == "__main__":
    model = load_model()
    for path in sys.argv[1:]:
        print(path)
        for cls, p in predict(model, path)[:3]:
            print(f"   {cls:12s} {p:.3f}")
