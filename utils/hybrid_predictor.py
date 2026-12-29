import logging
import os

import joblib

from utils.audio import load_audio
from utils.feature_extractor import features_from_audio
from utils.w2v import W2VClassifier

RF_PATH = "models/ml_model/rf_pipeline.pkl"
logger = logging.getLogger(__name__)


def _try_load(name, loader, path):
    try:
        model = loader(path)
        logger.info("%s model loaded: %s", name, path)
        return model
    except Exception:
        logger.exception("%s model could not be loaded: %s", name, path)
        return None


class HybridPredictor:
    def __init__(self):
        self.ml_model = _try_load("ML", joblib.load, RF_PATH)
        self.dl_model = _try_load("DL", lambda _: W2VClassifier(), "wav2vec2")
        if self.ml_model is None and self.dl_model is None:
            raise RuntimeError("Neither model could be loaded")
        self.config = {"ml_weight": 0.0, "threshold": 0.5}

    def scores(self, path):
        y = load_audio(path)
        if y is None:
            return None
        ml = dl = None
        if self.ml_model is not None:
            try:
                probs = self.ml_model.predict_proba(features_from_audio(y)[None])[0]
                ml = float(probs[list(self.ml_model.classes_).index(1)])
            except Exception:
                logger.exception("ML prediction failed")
        if self.dl_model is not None:
            try:
                dl = self.dl_model.p_real(path)
            except Exception:
                logger.exception("DL prediction failed")
        return ml, dl

    def predict(self, path):
        s = self.scores(path)
        if s is None:
            return None
        ml, dl = s
        if ml is None and dl is None:
            raise RuntimeError("Both predictions failed")
        if ml is not None and dl is not None:
            w, t = self.config["ml_weight"], self.config["threshold"]
            p, method = w * ml + (1 - w) * dl, "weighted_average"
        else:
            p, t = (ml, 0.5) if ml is not None else (dl, 0.5)
            method = "ml_only" if ml is not None else "dl_only"
        return {"ml": ml, "dl": dl, "hybrid": p, "is_real": p > t, "method": method}
