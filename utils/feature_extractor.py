import librosa
import numpy as np

from utils.audio import SR, load_audio


def features_from_audio(y):
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13)
    return np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        [
            librosa.feature.spectral_centroid(y=y, sr=SR).mean(),
            librosa.feature.spectral_rolloff(y=y, sr=SR).mean(),
            librosa.feature.spectral_bandwidth(y=y, sr=SR).mean(),
            librosa.feature.zero_crossing_rate(y).mean(),
            librosa.feature.chroma_stft(y=y, sr=SR).mean(),
            librosa.feature.rms(y=y).mean(),
        ],
    ])


def extract_features(path):
    y = load_audio(path)
    return None if y is None else features_from_audio(y)
