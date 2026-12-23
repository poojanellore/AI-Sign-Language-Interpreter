# AI Sign Language Interpreter

A real-time hand sign interpreter for the full alphabet (A-Z). It uses a
webcam, MediaPipe hand landmarks and a Random Forest model trained on your own
recorded samples.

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
src/camera.py           Opens the webcam and mirrors frames
src/hand_detector.py    MediaPipe HandLandmarker wrapper
src/drawer.py           Draws hand landmarks
src/data_collector.py   Saves and counts CSV samples
src/predictor.py        SignPredictor, PredictionSmoother, PhraseBuilder
src/ui.py               On-screen status, prediction, phrase and hints
src/utils.py            Letter list, feature flattening, constants
data/<LABEL>/           Training samples, one CSV per sample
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

Each CSV has 21 rows with `x,y,z` values, 63 numbers in total. The existing
A-E files already use this format.

Aim for at least 20 samples per letter (50 or more is better), with small
changes in hand position, angle and distance from the camera.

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

The model trains on whatever labels exist in `data/`, so A-E only still
works. Add data for other letters and run `train.py` again to include them.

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

The repository already has samples for A, B, C, D and E only. Letters
F-Z still need samples. Run `python train.py` or open `app.py` to see the
exact list of missing letters.

Tests use synthetic landmarks and do not need a webcam:

```bash
python -m unittest discover -s tests -v
```

More details are in [docs/architecture.md](docs/architecture.md) and
[docs/roadmap.md](docs/roadmap.md).
