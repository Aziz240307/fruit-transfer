"""Build the tables and figures of the report from the saved files only."""
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import CLASSES, EXPERIMENTS, RUNS
from metrics import accuracy, confusion_matrix, f1_per_class, macro_f1, read_predictions

FIG = Path("outputs/figures")
FIG.mkdir(parents=True, exist_ok=True)


def read_run(exp, seed):
    return read_predictions(f"outputs/predictions/{exp}_seed{seed}.csv")


def results_table():
    lines = ["| Experiment | Seeds | Accuracy | Macro-F1 | " + " | ".join(f"F1 {c}" for c in CLASSES) + " |",
             "|---" * (4 + len(CLASSES)) + "|"]
    for exp in EXPERIMENTS:
        runs = [read_run(e, s) for e, s in RUNS if e == exp]
        def show(values):
            return f"{mean(values):.3f} ± {stdev(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"
        per_class = list(zip(*[f1_per_class(t, p) for _, t, p in runs]))
        lines.append(f"| {exp} | {len(runs)} | {show([accuracy(t, p) for _, t, p in runs])} | "
                     f"{show([macro_f1(t, p) for _, t, p in runs])} | "
                     + " | ".join(f"{mean(v):.3f}" for v in per_class) + " |")
    Path("outputs/results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def loss_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, exp, title in zip(axes, ["scratch", "finetune"], ["Small CNN from scratch", "Fine-tuned ResNet18"]):
        for seed in (0, 1, 2):
            with open(f"outputs/history/{exp}_seed{seed}.csv") as f:
                rows = list(csv.DictReader(f))
            epochs = [int(r["epoch"]) for r in rows]
            ax.plot(epochs, [float(r["train_loss"]) for r in rows], color="#2a78d6", alpha=0.75,
                    label="train" if seed == 0 else None)
            ax.plot(epochs, [float(r["val_loss"]) for r in rows], color="#eb6834", alpha=0.75,
                    label="validation" if seed == 0 else None)
        ax.set(title=f"{title} (3 seeds)", xlabel="epoch", ylabel="cross-entropy loss", ylim=(0, None))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "loss_curves.png", dpi=200)


def confusion_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, exp, title in zip(axes, ["scratch", "finetune"], ["Small CNN from scratch", "Fine-tuned ResNet18"]):
        _, true, pred = read_run(exp, 0)
        matrix = confusion_matrix(true, pred)
        ax.imshow(matrix, cmap="Blues")
        biggest = max(map(max, matrix))
        for i, row in enumerate(matrix):
            for j, n in enumerate(row):
                ax.text(j, i, n, ha="center", va="center", color="white" if n > biggest / 2 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set(title=f"{title}, seed 0", xlabel="predicted", ylabel="true")
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png", dpi=200)


def results_by_place():
    """Accuracy for each kind of photo (pile, hand), if the sub-folders were used."""
    with open("test_set/labels.csv", encoding="utf-8") as f:
        place = {r["file"]: r["place"] for r in csv.DictReader(f)}
    lines = ["| Photos | Number | Scratch accuracy | Fine-tuned accuracy |", "|---|---|---|---|"]
    for name in sorted(set(place.values()) - {""}):
        cells = []
        for exp in ("scratch", "finetune"):
            scores = []
            for seed in (0, 1, 2):
                rows = [r for r in read_run(exp, seed)[0] if place[r["file"]] == name]
                scores.append(sum(r["true"] == r["pred"] for r in rows) / len(rows))
            cells.append(f"{mean(scores):.3f} ± {stdev(scores):.3f}")
        lines.append(f"| {name} | {len(rows)} | {cells[0]} | {cells[1]} |")
    if len(lines) > 2:
        Path("outputs/results_by_place.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))


def error_files():
    """Collect errors to analyse. The 'cause' column in outputs/errors.csv is filled by hand.

    We start with the fine-tuned model, seed 0. If it has fewer than 10 errors,
    errors of the other seeds and then of the baseline are added.
    """
    errors, used = [], set()
    for exp, seed in [("finetune", 0), ("finetune", 1), ("finetune", 2), ("scratch", 0)]:
        rows, _, _ = read_run(exp, seed)
        wrong = [r for r in rows if r["true"] != r["pred"]]
        print(f"errors of {exp}_seed{seed}: {len(wrong)} of {len(rows)}")
        if len(errors) < 10:
            wrong.sort(key=lambda r: -float(r["p_" + r["pred"]]))    # most confident mistakes first
            for r in wrong:
                if r["file"] not in used:
                    used.add(r["file"])
                    errors.append(dict(run=f"{exp}_seed{seed}", file=r["file"], true=r["true"],
                                       pred=r["pred"], confidence=f"{float(r['p_' + r['pred']]):.2f}", cause=""))
    if not errors:
        return
    path = Path("outputs/errors.csv")
    if not path.exists():                                        # never overwrite manual work
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, errors[0].keys())
            writer.writeheader()
            writer.writerows(errors)
    shown = errors[:20]
    n_rows = (len(shown) + 4) // 5
    fig, axes = plt.subplots(n_rows, 5, figsize=(12, 2.9 * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, shown):
        ax.imshow(Image.open(f"test_set/{r['file']}"))
        ax.set_title(f"{r['run']}\n{r['file'].split('/')[1]}\ntrue {r['true']}, said {r['pred']} "
                     f"{r['confidence']}", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "errors.png", dpi=150)


if __name__ == "__main__":
    results_table()
    results_by_place()
    loss_curves()
    confusion_figure()
    error_files()
