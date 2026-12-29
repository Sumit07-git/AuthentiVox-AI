import argparse

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve

from utils.dataset import get_splits, list_folder
from utils.hybrid_predictor import HybridPredictor


def report(name, y, p):
    pred = (p > 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y, p)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    print(f"\n=== {name} ===")
    print(f"Accuracy {accuracy_score(y, pred):.4f}   EER {(fpr[i] + 1 - tpr[i]) / 2:.4f}")
    print(f"Real called fake: {cm[1, 0]}/{cm[1].sum()}   Fake called real: {cm[0, 1]}/{cm[0].sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", help="folder containing real/ and fake/")
    args = ap.parse_args()
    model = HybridPredictor()
    if model.ml_model is None or model.dl_model is None:
        raise SystemExit("Both models must load.")
    items = list_folder(args.folder) if args.folder else get_splits()["test"]

    y, ml, dl = [], [], []
    for path, label in items:
        s = model.scores(path)
        if s is None or None in s:
            continue
        y.append(label)
        ml.append(s[0])
        dl.append(s[1])
    print(f"Scored {len(y)} of {len(items)} files")
    report("Random Forest (baseline)", np.array(y), np.array(ml))
    report("wav2vec 2.0 + logistic regression", np.array(y), np.array(dl))


if __name__ == "__main__":
    main()
