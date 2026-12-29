import os
import random

EXT = (".wav", ".mp3", ".flac", ".ogg")
DATA_DIR = "data/for-2seconds"
LIMITS = {"train": 3000, "val": None, "test": None}
FOLDERS = {"train": "training", "val": "validation", "test": "testing"}


def list_folder(root, limit=None):
    items = []
    for name, label in (("real", 1), ("fake", 0)):
        folder = os.path.join(root, name)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EXT))
        if not files:
            raise ValueError(f"No audio files in {folder}")
        if limit and len(files) > limit:
            files = random.Random(42).sample(files, limit)
        items += [(os.path.join(folder, f), label) for f in files]
    return items


def get_splits():
    return {k: list_folder(os.path.join(DATA_DIR, FOLDERS[k]), LIMITS[k]) for k in FOLDERS}
