import librosa
import numpy as np

from utils.spectrogram_generator import SpectrogramGenerator

_generator = SpectrogramGenerator()
SR = _generator.sr
N_MELS = _generator.n_mels
N_FRAMES = _generator.n_frames


def load_audio(path):
    y, _ = librosa.load(path, sr=SR, duration=30)
    if y.size == 0 or np.abs(y).max() < 1e-4:
        return None
    y, _ = librosa.effects.trim(y, top_db=40)
    if len(y) < SR // 2:
        return None
    return y / np.abs(y).max()


def cnn_input(y):
    return _generator.prepare_for_cnn(_generator.generate_melspectrogram(y))
