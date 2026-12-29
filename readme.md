# AuthentiVox AI

A Flask web app that checks whether a speech recording is real or AI-generated.

## Features

- Upload WAV, MP3, FLAC or OGG audio (up to 60 seconds, 16 MB)
- Real or fake verdict with a confidence score
- Mel spectrogram of the uploaded clip
- Analysis history in the browser
- Uploaded audio is deleted after analysis

## How it works

```
audio ─┬─ wav2vec 2.0 (frozen) ─ logistic regression ─ verdict
       └─ 32 handcrafted features ─ Random Forest ──── shown for comparison
```

- **Main model:** `facebook/wav2vec2-base` hidden layer 5, averaged over time, then logistic regression.
- **Baseline:** Random Forest on MFCC, spectral, zero-crossing, chroma and energy features. It does not affect the verdict while both models load. If the main model fails to load, the app falls back to it.

## Results

Fake-or-Real (FoR) `for-2sec` test set, 1,088 clips:

| Model | Accuracy | EER |
|---|---|---|
| Random Forest, 32 features (baseline) | 49.4% | 52.2% |
| wav2vec 2.0 + logistic regression | **80.2%** | **17.8%** |

The baseline reached about 97% on validation but failed on the test set, which uses a
voice generator and real voices not seen in training.

## Limitations

- About one in three fake test clips (187 of 544) passed as real.
- Real recordings from a different microphone or room may be flagged as fake.
- The final approach was chosen after seeing test results, and it has not been tested on a second dataset.
- This is a screening aid, not proof that audio is real or fake.

## Setup

Requires Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Download the `for-2sec` version of the Fake-or-Real dataset and arrange it as:

```
data/for-2seconds/
    training/    real/  fake/
    validation/  real/  fake/
    testing/     real/  fake/
```

Trained models and data are not included in this repository.

## Train, evaluate and run

```bash
python train_ml_model.py   # Random Forest baseline
python train_w2v.py        # main classifier; downloads wav2vec 2.0 on first run
python evaluate.py         # test set results
python app.py              # open http://localhost:7860
```

Training uses up to 3,000 files per class (`LIMITS` in `utils/dataset.py`).
`train_w2v.py` caches features in `models/w2v/*.npz`; delete them if the data changes.

## Project structure

```
app.py               Flask server
train_ml_model.py    baseline training
train_w2v.py         main model training
evaluate.py          test evaluation
utils/               audio loading, features, models, dataset splits
templates/, static/  web interface
```

## Tech stack

Python, Flask, PyTorch, Transformers, scikit-learn, librosa, HTML, CSS, JavaScript

## Author

Sumit Samal