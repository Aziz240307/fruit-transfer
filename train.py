"""Train one experiment:  python train.py --exp finetune --seed 0
Train all of them:       python train.py --all
"""
import argparse
import csv
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import BATCH_SIZE, CLASSES, EXPERIMENTS, RUNS
from data import FruitDataset, eval_transform, train_transforms
from metrics import macro_f1
from models import build_model

DATA = "data/GroceryStoreDataset/dataset"
LOG = Path("outputs/experiment_log.csv")
LOG_FIELDS = ["started", "run", "status", "model", "augment", "lr", "epochs", "seed",
              "best_epoch", "val_loss", "val_acc", "val_macro_f1", "seconds", "device", "note"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test_set_is_committed():
    """The test set must be in the git history before any training."""
    result = subprocess.run(["git", "log", "--format=%cI", "--", "test_set/labels.csv"],
                            capture_output=True, text=True)
    return result.stdout.strip() != ""


def write_log(row):
    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_epoch(model, loader, loss_fn, device, optimizer=None, frozen=False):
    """One pass over the data. With an optimizer it trains, without it only evaluates."""
    training = optimizer is not None
    # A frozen network stays in eval mode, otherwise BatchNorm would still change its statistics
    model.train(training and not frozen)
    total_loss, true, pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)               # forward pass
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()            # remove old gradients
                loss.backward()                  # backpropagation: compute gradients
                optimizer.step()                 # update the weights
            total_loss += loss.item() * len(labels)
            true += [CLASSES[i] for i in labels.tolist()]
            pred += [CLASSES[i] for i in logits.argmax(dim=1).tolist()]
    acc = sum(t == p for t, p in zip(true, pred)) / len(true)
    return total_loss / len(true), acc, macro_f1(true, pred)


def train(exp, seed, epochs=None, pretrained=True):
    cfg = dict(EXPERIMENTS[exp])
    cfg["epochs"] = epochs or cfg["epochs"]
    run = f"{exp}_seed{seed}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log = dict(started=datetime.now().isoformat(timespec="seconds"), run=run, seed=seed,
               device=torch.cuda.get_device_name() if device == "cuda" else "cpu", **cfg)
    start = time.time()
    try:
        set_seed(seed)
        train_set = FruitDataset("splits/train.csv", DATA, train_transforms[cfg["augment"]])
        val_set = FruitDataset("splits/val.csv", DATA, eval_transform)
        train_loader = DataLoader(train_set, BATCH_SIZE, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_set, BATCH_SIZE, num_workers=2)

        model = build_model(cfg["model"], pretrained).to(device)
        loss_fn = nn.CrossEntropyLoss()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=1e-4)

        best, history = None, []
        for epoch in range(1, cfg["epochs"] + 1):
            tr_loss, tr_acc, _ = run_epoch(model, train_loader, loss_fn, device, optimizer,
                                            frozen=cfg["model"] == "resnet18_frozen")
            va_loss, va_acc, va_f1 = run_epoch(model, val_loader, loss_fn, device)
            history.append([epoch, tr_loss, tr_acc, va_loss, va_acc, va_f1])
            print(f"{run} {epoch:2d}/{cfg['epochs']}  train loss {tr_loss:.3f}  "
                  f"val loss {va_loss:.3f}  val acc {va_acc:.3f}  val macro-F1 {va_f1:.3f}")
            if best is None or va_f1 > best["val_macro_f1"]:     # keep the best epoch
                best = dict(best_epoch=epoch, val_loss=round(va_loss, 4),
                            val_acc=round(va_acc, 4), val_macro_f1=round(va_f1, 4))
                Path("weights").mkdir(exist_ok=True)
                torch.save(model.state_dict(), f"weights/{run}.pt")

        Path("outputs/history").mkdir(parents=True, exist_ok=True)
        with open(f"outputs/history/{run}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"])
            writer.writerows(history)
        write_log(dict(log, status="ok", seconds=round(time.time() - start), **best))
    except BaseException as error:               # failed runs stay in the log too
        write_log(dict(log, status="failed", seconds=round(time.time() - start),
                       note=f"{type(error).__name__}: {error}"))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=EXPERIMENTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if not args.all and not args.exp:
        parser.error("give --exp NAME or --all")
    if not test_set_is_committed():
        raise SystemExit("STOP: commit and push test_set/ before training.")
    for exp, seed in (RUNS if args.all else [(args.exp, args.seed)]):
        train(exp, seed, args.epochs)
