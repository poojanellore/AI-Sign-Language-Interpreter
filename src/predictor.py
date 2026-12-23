import os

import joblib
import numpy as np

from src.utils import FEATURES_PER_SAMPLE


DEFAULT_MODEL_PATH = "models/sign_model.pkl"
DEFAULT_MIN_CONFIDENCE = 0.6


class SignPredictor:
    """Load the trained model and predict a letter with a confidence score."""

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        min_confidence=DEFAULT_MIN_CONFIDENCE,
    ):
        self.model_path = model_path
        self.min_confidence = min_confidence
        self.model = None
        self.error = None
        self._load()

    def _load(self):
        if not os.path.exists(self.model_path):
            self.error = f"Model file not found: {self.model_path}"
            return

        try:
            model = joblib.load(self.model_path)
        except Exception as error:
            self.error = f"Could not load model: {error}"
            return

        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            self.error = "Model file is not a trained classifier."
            return

        self.model = model

    @property
    def is_ready(self):
        return self.model is not None

    @property
    def labels(self):
        if self.model is None:
            return []
        return [str(label) for label in self.model.classes_]

    def predict(self, features):
        """Return (letter, confidence). Letter is None when not confident."""
        if self.model is None:
            return None, 0.0

        values = np.asarray(features, dtype=float).reshape(1, -1)
        expected = getattr(self.model, "n_features_in_", FEATURES_PER_SAMPLE)

        if values.shape[1] != expected:
            return None, 0.0

        try:
            probabilities = self.model.predict_proba(values)[0]
        except Exception:
            return None, 0.0

        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])

        if confidence < self.min_confidence:
            return None, confidence

        return str(self.model.classes_[best_index]), confidence


class PredictionSmoother:
    """Smooth predictions over a few frames to stop flickering."""

    def __init__(self, window=5, min_votes=3):
        self.window = window
        self.min_votes = min_votes
        self.history = []

    def update(self, prediction):
        """Add one frame prediction and return the stable letter or None."""
        if prediction is None:
            self.history = []
            return None

        self.history.append(prediction)
        if len(self.history) > self.window:
            self.history.pop(0)

        best = max(set(self.history), key=self.history.count)

        if self.history.count(best) >= self.min_votes:
            return best

        return None

    def reset(self):
        self.history = []


class PhraseBuilder:
    """Add a letter to a phrase when it is held steady for some frames."""

    def __init__(self, hold_frames=15, max_length=30):
        self.hold_frames = hold_frames
        self.max_length = max_length
        self.phrase = ""
        self.pending = None
        self.held_frames = 0
        self.added = False

    def update(self, stable_prediction):
        if stable_prediction is None:
            self.pending = None
            self.held_frames = 0
            self.added = False
            return self.phrase

        if stable_prediction != self.pending:
            self.pending = stable_prediction
            self.held_frames = 0
            self.added = False

        self.held_frames += 1

        if self.held_frames >= self.hold_frames and not self.added:
            self.phrase = (self.phrase + stable_prediction)[-self.max_length:]
            self.added = True

        return self.phrase

    def backspace(self):
        self.phrase = self.phrase[:-1]
        return self.phrase

    def clear(self):
        self.phrase = ""
        return self.phrase
