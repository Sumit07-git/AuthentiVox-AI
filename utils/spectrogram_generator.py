import librosa
import numpy as np


class SpectrogramGenerator:

    def __init__(self, sr=22050, n_mels=128, n_fft=2048, hop_length=512, clip_seconds=4):
        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_samples = sr * clip_seconds
        self.n_frames = 1 + self.n_samples // hop_length

    def generate_melspectrogram(self, y):
        y = np.tile(y, int(np.ceil(self.n_samples / len(y))))[:self.n_samples]
        mel = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_mels=self.n_mels, n_fft=self.n_fft,
            hop_length=self.hop_length)
        return librosa.power_to_db(mel, ref=np.max)

    def prepare_for_cnn(self, mel_db):
        return ((mel_db + 80.0) / 80.0).astype(np.float32)[..., np.newaxis]
