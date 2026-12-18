"""Metrics computed by hand from saved predictions. No model is needed.

Recompute any number from the report:
    python metrics.py outputs/predictions/finetune_seed0.csv
"""
import csv
import sys

from config import CLASSES


def confusion_matrix(true, pred):
    """matrix[i][j] = how many images of class i were predicted as class j"""
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    for t, p in zip(true, pred):
        matrix[CLASSES.index(t)][CLASSES.index(p)] += 1
    return matrix


def accuracy(true, pred):
    return sum(t == p for t, p in zip(true, pred)) / len(true)


def f1_per_class(true, pred):
    matrix = confusion_matrix(true, pred)
    scores = []
    for c in range(len(CLASSES)):
        tp = matrix[c][c]
        fn = sum(matrix[c]) - tp                    # rest of the row: missed
        fp = sum(row[c] for row in matrix) - tp     # rest of the column: false alarms
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return scores


def macro_f1(true, pred):
    scores = f1_per_class(true, pred)
    return sum(scores) / len(scores)


def read_predictions(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows, [r["true"] for r in rows], [r["pred"] for r in rows]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        _, true, pred = read_predictions(path)
        print(f"\n{path}  ({len(true)} images)")
        print(f"accuracy {accuracy(true, pred):.4f}   macro-F1 {macro_f1(true, pred):.4f}")
        for cls, score in zip(CLASSES, f1_per_class(true, pred)):
            print(f"  F1 {cls:12s} {score:.4f}")
        print("confusion matrix (rows = true, columns = predicted):")
        print(" " * 12 + "".join(f"{c[:6]:>8s}" for c in CLASSES))
        for cls, row in zip(CLASSES, confusion_matrix(true, pred)):
            print(f"{cls:12s}" + "".join(f"{n:8d}" for n in row))
