import time

import cv2

from src.ui import UI
from src.drawer import Drawer
from src.camera import Camera
from src.hand_detector import HandDetector
from src.data_collector import DataCollector
from src.predictor import SignPredictor, PredictionSmoother, PhraseBuilder
from src.utils import LETTERS, landmarks_to_features


def get_missing_letters(collector):
    return [
        letter
        for letter in LETTERS
        if collector.get_sample_count(letter) == 0
    ]


def main():
    try:
        camera = Camera()
    except RuntimeError as error:
        print(error)
        return 1

    detector = HandDetector()
    drawer = Drawer()
    collector = DataCollector()
    ui = UI()
    predictor = SignPredictor()
    smoother = PredictionSmoother()
    phrase_builder = PhraseBuilder()

    missing_letters = get_missing_letters(collector)

    # Start on the first letter that still needs samples, if any.
    if missing_letters:
        current_label = missing_letters[0]
    else:
        current_label = "A"

    sample_count = collector.get_sample_count(current_label)

    status_message = ""
    status_time = 0

    if not predictor.is_ready:
        status_message = "Model not loaded. Collect samples and run train.py."
        status_time = time.time()
    elif missing_letters:
        status_message = (
            f"No samples yet for: {' '.join(missing_letters)}. "
            "Press Tab for the next missing letter."
        )
        status_time = time.time()

    last_timestamp = 0

    try:
        while True:
            frame = camera.get_frame()

            if frame is None:
                break

            timestamp = int(time.monotonic() * 1000)
            if timestamp <= last_timestamp:
                timestamp = last_timestamp + 1
            last_timestamp = timestamp

            result = detector.detect(frame, timestamp)
            key = cv2.waitKey(1) & 0xFF
            hand_detected = bool(result.hand_landmarks)

            prediction = None
            confidence = 0.0

            # -----------------------------
            # Keyboard Controls
            # -----------------------------
            if key == 27:  # ESC
                break

            elif ord("a") <= key <= ord("z") or ord("A") <= key <= ord("Z"):
                current_label = chr(key).upper()
                sample_count = collector.get_sample_count(current_label)
                status_message = (
                    f"Selected {current_label} ({sample_count} samples)."
                )
                status_time = time.time()

            elif key == 9:  # Tab: jump to next letter without samples
                missing = get_missing_letters(collector)

                if missing:
                    next_missing = None

                    for letter in LETTERS:
                        if letter in missing and letter > current_label:
                            next_missing = letter
                            break

                    if next_missing is None:
                        next_missing = missing[0]

                    current_label = next_missing
                    sample_count = collector.get_sample_count(current_label)
                    status_message = (
                        f"Next missing letter: {current_label} (0 samples). "
                        "Press Space to save."
                    )
                else:
                    status_message = "All 26 letters have samples."

                status_time = time.time()

            elif key == 8 or key == 127:  # Backspace
                phrase_builder.backspace()
                status_message = "Deleted last letter from phrase."
                status_time = time.time()

            # -----------------------------
            # Hand Detection and Prediction
            # -----------------------------
            if hand_detected:
                hand = result.hand_landmarks[0]

                # Draw hand landmarks
                drawer.draw(frame, hand)

                features = landmarks_to_features(hand)
                predicted_letter, confidence = predictor.predict(features)
                prediction = smoother.update(predicted_letter)

                # -----------------------------
                # Save Sample
                # -----------------------------
                if key == 32:  # Space
                    collector.save_sample(hand, current_label)
                    sample_count = collector.get_sample_count(current_label)
                    missing_letters = get_missing_letters(collector)
                    status_message = (
                        f"Saved sample for {current_label} "
                        f"({sample_count} total)."
                    )
                    status_time = time.time()
            else:
                smoother.reset()
                prediction = None

                if key == 32:
                    status_message = "No hand detected. Cannot save a sample."
                    status_time = time.time()

            phrase = phrase_builder.update(prediction)

            # Clear status message after a few seconds
            if status_message and (time.time() - status_time > 4):
                status_message = ""

            ui.draw(
                frame,
                hand_detected=hand_detected,
                current_label=current_label,
                sample_count=sample_count,
                prediction=prediction,
                confidence=confidence,
                phrase=phrase,
                status_message=status_message,
                missing_letters=missing_letters,
                model_ready=predictor.is_ready,
            )

            cv2.imshow("AI Sign Language Interpreter", frame)

    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
