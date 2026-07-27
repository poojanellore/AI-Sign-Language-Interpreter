import os
import csv
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier

X = []
y = []

data_path = "data"

if not os.path.exists(data_path):
    print("Error: 'data' folder not found")
    exit()

for label in os.listdir(data_path):

    label_folder = os.path.join(data_path, label)

    if not os.path.isdir(label_folder):
        continue

    for file in os.listdir(label_folder):

        if not file.endswith(".csv"):
            continue

        file_path = os.path.join(label_folder, file)

        landmarks = []

        with open(file_path, "r") as csv_file:

            reader = csv.reader(csv_file)

            for row in reader:

                landmarks.extend([
                    float(row[0]),
                    float(row[1]),
                    float(row[2])
                ])

        # Make sure every sample has exactly 63 features
        if len(landmarks) == 63:
            X.append(landmarks)
            y.append(label)

# -----------------------------
# Check Dataset
# -----------------------------

print(f"Loaded {len(X)} samples")

if len(X) == 0:
    print("No samples found")
    exit()

print(f"Labels: {sorted(set(y))}")
print(f"Features per sample: {len(X[0])}")

# -----------------------------
# Convert to NumPy Arrays
# -----------------------------

X = np.array(X)
y = np.array(y)

# -----------------------------
# Train Model
# -----------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

print("Model trained")


os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sign_model.pkl")

print("Model saved to models/sign_model.pkl")