import os

import joblib
import librosa
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from utils.dataset import get_splits

NAME = "facebook/wav2vec2-base"
LAYER = 5


def embed(items, processor, model, cache):
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["y"]
    X, y = [], []
    for i, (path, label) in enumerate(items, 1):
        audio, _ = librosa.load(path, sr=16000, duration=10)
        audio, _ = librosa.effects.trim(audio, top_db=40)
        if len(audio) < 8000 or np.abs(audio).max() < 1e-4:
            continue
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        X.append(out.hidden_states[LAYER].mean(dim=1)[0].numpy())
        y.append(label)
        if i % 200 == 0:
            print(f"  {i}/{len(items)}", flush=True)
    X, y = np.array(X), np.array(y)
    np.savez(cache, X=X, y=y)
    return X, y

 
def report(name, clf, X, y):
    p = clf.predict_proba(X)[:, 1]
    pred = (p > 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print(f"\n=== {name} ===")
    print(f"Accuracy {accuracy_score(y, pred):.4f}   EER {(fpr[i] + 1 - tpr[i]) / 2:.4f}")
    print(f"Real called fake: {cm[1, 0]}/{cm[1].sum()}   Fake called real: {cm[0, 1]}/{cm[0].sum()}")


def main():
    processor = Wav2Vec2FeatureExtractor.from_pretrained(NAME)
    model = Wav2Vec2Model.from_pretrained(NAME).eval()
    os.makedirs("models/w2v", exist_ok=True)
    data = {}
    for split, items in get_splits().items():
        print(f"Embedding {split}: {len(items)} files")
        data[split] = embed(items, processor, model, f"models/w2v/{split}.npz")

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
    clf.fit(*data["train"])
    joblib.dump(clf, "models/w2v/classifier.pkl")
    report("Validation", clf, *data["val"])
    report("Test", clf, *data["test"])


if __name__ == "__main__":
    main()