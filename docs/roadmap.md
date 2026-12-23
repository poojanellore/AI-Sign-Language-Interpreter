# Roadmap

## Done

- Webcam capture, MediaPipe hand detection and landmark drawing.
- CSV sample collection for all letters A-Z.
- Label selection with letter keys, `Tab` for the next missing letter,
  on-screen sample count and missing-letter list.
- Random Forest training with per-label counts, small-class warnings,
  missing-letter report and quick cross-validation accuracy.
- `SignPredictor` with confidence score and graceful handling of a missing
  or invalid model.
- Prediction smoothing over 5 frames and a simple held-letter phrase line.
- Phrase delete with `Backspace`.
- README, architecture notes and an automated synthetic-data pipeline test.
- Imported the public Kaggle "ASL Gesture Dataset Using Media Pipe" (Apache
  2.0): 2,093 samples for A-Z into `data/<LABEL>/external_<n>.csv`.
- Wrist-centered, hand-size-scaled input normalization shared by training and
  live prediction; model trained on all 26 letters (94.6% 3-fold CV).

## Next

- Record a few real samples per letter, especially F-Z, to check the model on
  your own webcam and add them to training.
- Retrain with `python train.py` after adding new letters.
- Add more samples for weak letters (M, N, R).
- Optional: add motion features for J and Z, which are moving letters in ASL.
- Optional future work: two-hand signs, word-level signs, spaces between
  words, text-to-speech output and a packaged model download.
