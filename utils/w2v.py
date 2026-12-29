import joblib
import librosa
import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

NAME = "facebook/wav2vec2-base"
LAYER = 5
CLASSIFIER_PATH = "models/w2v/classifier.pkl"


class W2VClassifier:
    def __init__(self):
        self.classifier = joblib.load(CLASSIFIER_PATH)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(NAME)
        self.encoder = Wav2Vec2Model.from_pretrained(NAME).eval()

    def p_real(self, path):
        audio, _ = librosa.load(path, sr=16000, duration=10)
        audio, _ = librosa.effects.trim(audio, top_db=40)
        if len(audio) < 8000 or np.abs(audio).max() < 1e-4:
            return None
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = self.encoder(**inputs, output_hidden_states=True)
        x = out.hidden_states[LAYER].mean(dim=1).numpy()
        return float(self.classifier.predict_proba(x)[0, 1])
