import csv
import os
import tempfile
import unittest

import train
from src.data_collector import DataCollector
from src.predictor import PhraseBuilder, PredictionSmoother, SignPredictor
from src.utils import LETTERS, landmarks_to_features


class FakePoint:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


def make_hand(letter_index):
    """Make deterministic synthetic landmarks for one letter."""
    points = []

    for index in range(21):
        # Shape depends on the letter; wrist position and size vary a little.
        points.append(FakePoint(
            letter_index * 0.01 + index * (0.005 + 0.002 * letter_index),
            0.1 + index * (0.01 + 0.001 * letter_index),
            -0.001 * index * (1 + letter_index * 0.05),
        ))

    return points


class PipelineTest(unittest.TestCase):

    def test_collect_train_predict_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = os.path.join(temp_dir, "data")
            model_path = os.path.join(temp_dir, "models", "sign_model.pkl")
            collector = DataCollector(data_dir=data_dir)

            labels = ["A", "B", "F", "Z"]

            for label in labels:
                for _ in range(6):
                    collector.save_sample(
                        make_hand(LETTERS.index(label)),
                        label,
                    )

            # Check the saved CSV format used by the existing A-E data.
            folder = os.path.join(data_dir, "A")
            files = [f for f in os.listdir(folder) if f.endswith(".csv")]
            self.assertEqual(len(files), 6)

            with open(os.path.join(folder, "sample_1.csv"), newline="") as file:
                rows = list(csv.reader(file))

            self.assertEqual(len(rows), 21)
            self.assertEqual(len(rows[0]), 3)

            # Load, report and train.
            X, y, skipped = train.load_dataset(data_dir)
            self.assertEqual(skipped, 0)
            self.assertEqual(len(X), 24)
            self.assertEqual(len(X[0]), 63)

            counts, missing = train.print_dataset_report(y, data_dir)
            self.assertEqual(counts, {"A": 6, "B": 6, "F": 6, "Z": 6})
            self.assertNotIn("A", missing)
            self.assertIn("C", missing)
            self.assertEqual(len(missing), 22)

            model = train.train_model(X, y, model_path)
            self.assertTrue(os.path.exists(model_path))
            self.assertIsNotNone(model)

            # Predictor returns letter and confidence for each trained label.
            predictor = SignPredictor(model_path=model_path, min_confidence=0.5)
            self.assertTrue(predictor.is_ready)
            self.assertEqual(set(predictor.labels), set(labels))

            for label in labels:
                features = landmarks_to_features(
                    make_hand(LETTERS.index(label))
                )
                predicted, confidence = predictor.predict(features)
                self.assertEqual(predicted, label)
                self.assertGreaterEqual(confidence, 0.5)

            # Low confidence is handled gracefully.
            strict = SignPredictor(
                model_path=model_path,
                min_confidence=1.01,
            )
            predicted, confidence = strict.predict(
                landmarks_to_features(make_hand(LETTERS.index("A")))
            )
            self.assertIsNone(predicted)
            self.assertGreater(confidence, 0.0)

            # Missing model is handled gracefully.
            missing_predictor = SignPredictor(
                model_path=os.path.join(temp_dir, "missing.pkl")
            )
            self.assertFalse(missing_predictor.is_ready)
            self.assertIsNotNone(missing_predictor.error)
            self.assertEqual(missing_predictor.predict([0.0] * 63), (None, 0.0))

    def test_prediction_smoothing(self):
        smoother = PredictionSmoother(window=5, min_votes=3)

        self.assertIsNone(smoother.update("A"))
        self.assertIsNone(smoother.update("A"))
        self.assertEqual(smoother.update("A"), "A")

        # A short flicker to B does not change the stable letter.
        self.assertEqual(smoother.update("B"), "A")

        smoother.reset()
        self.assertIsNone(smoother.update("B"))

    def test_phrase_builder(self):
        builder = PhraseBuilder(hold_frames=3)

        builder.update("A")
        builder.update("A")
        self.assertEqual(builder.phrase, "")

        # Held long enough: added once, not repeated every frame.
        builder.update("A")
        self.assertEqual(builder.phrase, "A")
        builder.update("A")
        builder.update("A")
        self.assertEqual(builder.phrase, "A")

        builder.update("B")
        builder.update("B")
        builder.update("B")
        self.assertEqual(builder.phrase, "AB")

        builder.backspace()
        self.assertEqual(builder.phrase, "A")


if __name__ == "__main__":
    unittest.main()
