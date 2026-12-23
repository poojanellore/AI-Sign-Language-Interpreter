# Architecture

## Data Flow

1. `src/camera.py` opens the webcam and mirrors each frame.
2. `src/hand_detector.py` runs MediaPipe `HandLandmarker` in video mode on
   the frame and returns up to one hand with 21 landmarks.
3. `src/drawer.py` draws the hand skeleton on the frame.
4. `src/utils.py::landmarks_to_features` flattens the 21 landmarks into 63
   numbers (x, y, z for each point) and normalizes them: subtract the wrist
   (landmark 0), then divide by the largest x/y distance from the wrist.
   Training applies the same `normalize_features` function when loading CSVs.
5. `src/predictor.py::SignPredictor` loads `models/sign_model.pkl` and
   returns `(letter, confidence)` from `predict_proba`. It returns
   `(None, confidence)` when the best probability is below the confidence
   threshold (0.6 by default). If the model file is missing or invalid, it
   reports the error and returns `(None, 0.0)` instead of crashing.
6. `PredictionSmoother` keeps the last 5 frame predictions and returns a
   letter only when it has at least 3 votes. This stops flickering and
   clears when no confident prediction exists.
7. `PhraseBuilder` appends a stable letter to the phrase after it is held
   for 15 frames. It adds each held letter once and resets when the stable
   letter changes or disappears.
8. `src/ui.py` draws status, selected label, sample count, prediction with
   confidence, phrase, missing letters and key hints.
9. `src/data_collector.py` saves the 21 landmarks of the visible hand as one
   CSV in `data/<LABEL>/` and counts samples for a label.

## Sample Format

Each sample is `data/<LABEL>/sample_<n>.csv` with 21 rows and 3 columns:

```
x,y,z
x,y,z
...
```

The 21 rows are in MediaPipe landmark order (wrist to fingertips). Flattened,
each sample has 63 features. Values are raw MediaPipe coordinates. Existing
A-E data and the imported public samples (`data/<LABEL>/external_<n>.csv`)
use this format.

`data/external/` holds the raw Kaggle CSV
(`asl_landmarks_final.csv`, Apache 2.0, from
https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks) and is
ignored by git. `scripts/import_asl_landmarks.py` converts its A-Z rows into
per-sample CSVs and skips the `space` and `del` rows.

## Training

`train.py` loads every `.csv` under letter folders `data/<LABEL>/` (it skips
other folders such as `data/external/`), keeps only samples with exactly 63
numeric values, applies `normalize_features`, prints per-label counts and
missing letters, runs a small stratified cross-validation check when
possible, then fits a `RandomForestClassifier` (100 trees, random state 42)
on all valid samples and saves it to `models/sign_model.pkl`.

Training works with any subset of labels. Labels with only a few samples get
a warning, and the cross-validation check is skipped when there are fewer
than 2 labels or fewer than 2 samples in a label.

## App Loop

`app.py` reads one key per frame:

- letter keys select the label (works with or without a hand),
- `Tab` selects the next letter with zero samples,
- `Space` saves a sample for the selected label when a hand is visible,
- `Backspace` removes the last phrase letter,
- `Esc` quits.

The selected label starts on the first missing letter, if any. Predictions
run only when a hand is detected. The model may know fewer letters than the
collector supports; collecting data for a new letter requires retraining
before predictions can output it.
