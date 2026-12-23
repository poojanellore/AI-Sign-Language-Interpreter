"""Convert the public Kaggle landmark CSV into data/<LABEL>/*.csv files.

Source: https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks
File: asl_landmarks_final.csv (Apache 2.0 licence)
Columns: x0,y0,z0,...,x20,y20,z20,label

Usage:
    python scripts/import_asl_landmarks.py [csv_path] [data_dir]

Default csv_path: data/external/asl_landmarks_final.csv
Default data_dir: data
"""

import csv
import os
import sys

# Allow running as "python scripts/import_asl_landmarks.py"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import FEATURES_PER_SAMPLE, LETTERS


DEFAULT_CSV_PATH = os.path.join(
    "data", "external", "asl_landmarks_final.csv"
)
DEFAULT_DATA_DIR = "data"
SKIPPED_LABELS = {"SPACE", "DEL"}


def convert_csv(csv_path=DEFAULT_CSV_PATH, data_dir=DEFAULT_DATA_DIR):
    written = 0
    skipped = 0
    per_label = {}

    with open(csv_path, "r", newline="") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader, None)

        if header is None or len(header) < FEATURES_PER_SAMPLE + 1:
            raise ValueError("CSV file has an unexpected header.")

        for row in reader:
            if len(row) != FEATURES_PER_SAMPLE + 1:
                skipped += 1
                continue

            label = row[-1].strip().upper()

            if label not in LETTERS or label in SKIPPED_LABELS:
                skipped += 1
                continue

            try:
                values = [float(value) for value in row[:-1]]
            except ValueError:
                skipped += 1
                continue

            folder = os.path.join(data_dir, label)
            os.makedirs(folder, exist_ok=True)

            count = per_label.get(label, 0) + 1
            filename = os.path.join(folder, f"external_{count:04d}.csv")

            while os.path.exists(filename):
                count += 1
                filename = os.path.join(folder, f"external_{count:04d}.csv")

            with open(filename, "w", newline="") as sample_file:
                writer = csv.writer(sample_file)

                for index in range(0, FEATURES_PER_SAMPLE, 3):
                    writer.writerow(values[index:index + 3])

            per_label[label] = count
            written += 1

    return written, skipped, per_label


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV_PATH
    data_dir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DATA_DIR

    written, skipped, per_label = convert_csv(csv_path, data_dir)

    print(f"Wrote {written} samples to '{data_dir}'.")
    print(f"Skipped {skipped} rows (space, del, or invalid).")

    for label in LETTERS:
        if label in per_label:
            print(f"  {label}: {per_label[label]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
