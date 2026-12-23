import csv
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.utils import FEATURES_PER_SAMPLE, LETTERS, normalize_features


DATA_PATH = "data"
MODEL_PATH = "models/sign_model.pkl"
MIN_SAMPLES_PER_LABEL = 20


def load_sample(file_path):
    landmarks = []

    with open(file_path, "r", newline="") as csv_file:
        reader = csv.reader(csv_file)

        for row in reader:
            if len(row) < 3:
                return None
            landmarks.extend([
                float(row[0]),
                float(row[1]),
                float(row[2])
            ])

    # Make sure every sample has exactly 63 features
    if len(landmarks) != FEATURES_PER_SAMPLE:
        return None

    # Same transform as live prediction in app.py
    return normalize_features(landmarks)


def load_dataset(data_path=DATA_PATH):
    X = []
    y = []
    skipped = 0

    if not os.path.isdir(data_path):
        return X, y, skipped

    for label in sorted(os.listdir(data_path)):

        label_folder = os.path.join(data_path, label)

        if not os.path.isdir(label_folder):
            continue

        label = label.upper()

        # Skip non-letter folders such as data/external (raw downloads).
        if label not in LETTERS:
            continue

        for file in sorted(os.listdir(label_folder)):

            if not file.endswith(".csv"):
                continue

            file_path = os.path.join(label_folder, file)

            try:
                sample = load_sample(file_path)
            except (OSError, ValueError, IndexError):
                sample = None

            if sample is None:
                skipped += 1
                print(f"Skipped invalid sample: {file_path}")
                continue

            X.append(sample)
            y.append(label)

    return X, y, skipped


def print_dataset_report(y, data_path=DATA_PATH):
    counts = {}

    for label in y:
        counts[label] = counts.get(label, 0) + 1

    print("\nSamples per label:")

    for label in LETTERS:
        if label in counts:
            note = ""
            if counts[label] < MIN_SAMPLES_PER_LABEL:
                note = f"  (small class - aim for {MIN_SAMPLES_PER_LABEL}+ samples)"
            print(f"  {label}: {counts[label]}{note}")

    missing = [label for label in LETTERS if label not in counts]

    if missing:
        print("\nLetters still needing samples:")
        print("  " + " ".join(missing))
        print("  Open app.py, press the letter key, then press Space to save samples.")
    else:
        print("\nAll 26 letters have samples.")

    return counts, missing


def train_model(X, y, model_path=MODEL_PATH):
    X = np.array(X, dtype=float)
    y = np.array(y)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Quick accuracy check with cross-validation when the data allows it.
    labels, class_counts = np.unique(y, return_counts=True)
    min_count = int(class_counts.min())

    if len(labels) >= 2 and min_count >= 2:
        n_splits = min(3, min_count)
        folds = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )
        scores = cross_val_score(model, X, y, cv=folds)
        print(
            f"\nQuick accuracy check ({n_splits}-fold cross-validation): "
            f"{scores.mean() * 100:.1f}%"
        )
    else:
        print(
            "\nQuick accuracy check skipped: "
            "need at least 2 samples in 2 or more labels."
        )

    model.fit(X, y)

    model_folder = os.path.dirname(model_path) or "."
    os.makedirs(model_folder, exist_ok=True)
    joblib.dump(model, model_path)

    print(f"Model trained on {len(X)} samples")
    print(f"Labels in model: {' '.join(labels)}")
    print(f"Model saved to {model_path}")

    return model


def main():
    print(f"Loading data from '{DATA_PATH}'")

    X, y, skipped = load_dataset(DATA_PATH)

    if skipped:
        print(f"Skipped {skipped} invalid sample(s).")

    print(f"Loaded {len(X)} valid samples")

    if len(X) == 0:
        print("\nNo samples found. Open app.py and collect samples first.")
        return 1

    print_dataset_report(y, DATA_PATH)
    train_model(X, y, MODEL_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
