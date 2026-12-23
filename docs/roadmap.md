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

## Next

- Record real samples for F-Z (target 50+ per letter, like A-E).
- Retrain with `python train.py` after adding new letters.
- Check accuracy per letter and add more samples for weak letters.
- Optional future work: two-hand signs, word-level signs, spaces between
  words, text-to-speech output and a packaged model download.
