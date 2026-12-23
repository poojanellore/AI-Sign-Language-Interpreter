# AI Sign Language Interpreter

A real-time hand sign interpreter for the full alphabet (A-Z). It uses a
webcam, MediaPipe hand landmarks and a Random Forest model trained on a public
ASL landmark dataset plus your own recorded samples.

## Features

- Detects one hand and draws its 21 landmarks.
- Predicts a letter from 63 landmark values (x, y, z for 21 points).
- Shows a confidence score and smooths predictions over several frames.
- Builds a simple phrase when a letter is held steady.
- Collects training samples for any letter A-Z.
- Trains on all available letters and reports which letters still need data.

## Project Structure

```
app.py                  Webcam app: detection, prediction, sample collection, UI
train.py                Loads data/<LABEL>/*.csv, trains RandomForestClassifier
scripts/
  import_asl_landmarks.py  Converts the public Kaggle CSV into data/<LABEL>/*.csv
src/camera.py           Opens the webcam and mirrors frames
src/hand_detector.py    MediaPipe HandLandmarker wrapper
src/drawer.py           Draws hand landmarks
src/data_collector.py   Saves and counts CSV samples
src/predictor.py        SignPredictor, PredictionSmoother, PhraseBuilder
src/ui.py               On-screen status, prediction, phrase and hints
src/utils.py            Letter list, feature flattening and normalization
data/<LABEL>/           Training samples, one CSV per sample
data/external/          Raw public CSV (not tracked by git)
models/                 Trained model and MediaPipe hand model
tests/                  Automated pipeline test with synthetic landmarks
docs/                   Architecture and roadmap notes
```

## Setup

Python 3.12 was used during development.

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Training Data

The model is trained on two sources that use the same format (63 raw MediaPipe
landmark values per sample):

1. **Public dataset:** ["ASL Gesture Dataset Using Media Pipe"](https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks)
   by Jaisurya Prabu, licence **Apache 2.0**.
   - File: `asl_landmarks_final.csv`
   - Columns: `x0,y0,z0,...,x20,y20,z20,label` (64 columns)
   - Rows: 2,203. Labels: A-Z plus `space` (52) and `del` (58).
   - Coordinates are raw MediaPipe output: x and y around 0-1, z small and
     relative to the wrist.
   - `space` and `del` rows are skipped. The other 2,093 rows are converted to
     one file per sample at `data/<LABEL>/external_<n>.csv`.
2. **Your own samples:** 251 samples for A-E in `data/<LABEL>/sample_<n>.csv`.

The raw CSV is saved at `data/external/asl_landmarks_final.csv` and is
ignored by git. To import it again from a fresh download:

```bash
python scripts/import_asl_landmarks.py
```

The import script writes `data/<LABEL>/external_<n>.csv` and does not overwrite
existing files.

### Input Normalization

Raw coordinates depend on where the hand is in the frame and how close it is
to the camera. `src/utils.py::normalize_features` fixes this:

- subtract the wrist (landmark 0) from all 21 points,
- divide all values by the largest x/y distance from the wrist (hand size).

Training (`train.py` on load) and live prediction (`app.py` through
`landmarks_to_features`) both call this function. Existing CSV files stay in
raw format; the transform is applied when they are read.

## Collect Samples

Run the app:

```bash
python app.py
```

1. Press a letter key (`A`-`Z`) to select that letter. The UI shows the
   selected letter and its sample count.
2. Make the sign with your hand in front of the webcam.
3. Press `Space` to save one sample to `data/<LETTER>/sample_<n>.csv`.
4. Press `Tab` to jump to the next letter that has no samples yet.

Each CSV has 21 rows with `x,y,z` values, 63 numbers in total.

You should still record a few of your own samples for each letter, especially
F-Z, and run `python train.py` again. The public data comes from other people
and cameras, so your own samples check that the model works on your webcam.

## Train

```bash
python train.py
```

`train.py` prints:

- the sample count for each letter that has data,
- a warning for small classes,
- the list of letters that still need samples,
- a quick cross-validation accuracy score when enough data is available,
- the saved model path: `models/sign_model.pkl`.

The model trains on whatever labels exist in `data/`, so any subset of letters
works. Add data for other letters and run `train.py` again to include them.

### Current Accuracy

With all 26 letters (2,344 samples):

- 3-fold cross-validation in `train.py`: **94.6%**
- 5-fold cross-validation: **95.3%**
- Per-letter recall: J **96.9%**, Z **95.0%**
- Letters below 85% recall: M 77.8%, N 76.9%, R 81.0%

Notes on these numbers:

- The cross-validation split is random, so it can be optimistic: samples from
  the same source video or person may land in both training and test folds.
- J and Z are moving letters in real ASL. This dataset stores one hand shape
  per sample, with no motion. The model recognises the static J and Z hand
  shapes, not the full movement. Expect weaker results for J and Z on a live
  webcam until you add your own samples (and motion support, if wanted).
- A model trained only on public A-E data gets 61.4% on the 251 own A-E
  samples (C is the weakest at 9.8%). This shows that hand position, lighting
  and camera differ between sources. Your own samples are in the combined
  training set, so the full model does much better on them, but F-Z only have
  public data. Record your own F-Z samples to check and improve them.

## Run

```bash
python app.py
```

If `models/sign_model.pkl` is missing, broken, or saved with an incompatible
scikit-learn version, the app still opens. It shows that no model is loaded
and lets you collect samples. Run `train.py` to create a compatible model.

## Key Controls

| Key | Action |
| --- | --- |
| `A`-`Z` | Select a letter label |
| `Tab` | Select the next letter with no samples |
| `Space` | Save one sample for the selected letter (hand must be visible) |
| `Backspace` | Delete the last letter from the phrase |
| `Esc` | Quit |

`Q` is a letter key (for the letter Q). Use `Esc` to quit.

## Current Data Status

All 26 letters have training data: public samples for A-Z plus own samples for
A-E. Run `python train.py` or open `app.py` to see the exact sample counts.

Tests use synthetic landmarks and do not need a webcam:

```bash
python -m unittest discover -s tests -v
```

More details are in [docs/architecture.md](docs/architecture.md) and
[docs/roadmap.md](docs/roadmap.md).
