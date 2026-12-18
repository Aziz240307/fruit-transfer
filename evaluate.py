"""Run every trained model on the test set ONCE and save the predictions.
    python evaluate.py
"""
import csv
from pathlib import Path

import torch

from config import CLASSES, EXPERIMENTS, RUNS
from data import FruitDataset, eval_transform
from metrics import accuracy, macro_f1
from models import build_model

OUT = Path("outputs/predictions")


@torch.no_grad()
def predict_test_set(exp, seed, device):
    run = f"{exp}_seed{seed}"
    model = build_model(EXPERIMENTS[exp]["model"], pretrained=False)
    model.load_state_dict(torch.load(f"weights/{run}.pt", map_location="cpu"))
    model.to(device).eval()
    test = FruitDataset("test_set/labels.csv", "test_set", eval_transform)
    true, pred = [], []
    with open(OUT / f"{run}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true", "pred"] + [f"p_{c}" for c in CLASSES])
        for i in range(len(test)):
            image, label = test[i]
            probs = model(image.unsqueeze(0).to(device)).softmax(dim=1)[0].tolist()
            true.append(CLASSES[label])
            pred.append(CLASSES[probs.index(max(probs))])
            writer.writerow([test.rows[i]["file"], true[-1], pred[-1]] + [f"{p:.6f}" for p in probs])
    print(f"{run:20s} accuracy {accuracy(true, pred):.4f}  macro-F1 {macro_f1(true, pred):.4f}")


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit("The test set was already evaluated. Use metrics.py to see the numbers.")
    missing = [f"{e}_seed{s}" for e, s in RUNS if not Path(f"weights/{e}_seed{s}.pt").exists()]
    if missing:
        raise SystemExit(f"Train these runs first: {missing}")
    OUT.mkdir(parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for exp, seed in RUNS:
        predict_test_set(exp, seed, device)
