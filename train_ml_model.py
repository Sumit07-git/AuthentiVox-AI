import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from utils.dataset import get_splits
from utils.feature_extractor import extract_features


def load(items):
    X, y = [], []
    for path, label in items:
        f = extract_features(path)
        if f is not None:
            X.append(f)
            y.append(label)
    return np.array(X), np.array(y)


def main():
    splits = get_splits()
    X_train, y_train = load(splits["train"])
    X_val, y_val = load(splits["val"])
    model = Pipeline([("classifier", RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_split=8, min_samples_leaf=4,
        class_weight="balanced", random_state=42, n_jobs=-1))])
    model.fit(X_train, y_train)
    print(classification_report(y_val, model.predict(X_val), target_names=["fake", "real"]))
    os.makedirs("models/ml_model", exist_ok=True)
    joblib.dump(model, "models/ml_model/rf_pipeline.pkl")


if __name__ == "__main__":
    main()
