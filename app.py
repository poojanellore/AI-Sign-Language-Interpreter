import cv2
import time
import joblib

from src.ui import UI
from src.drawer import Drawer
from src.camera import Camera
from src.hand_detector import HandDetector
from src.data_collector import DataCollector


def main():
    camera = Camera()
    detector = HandDetector()
    drawer = Drawer()
    collector = DataCollector()
    ui = UI()

    # Load trained AI model
    model = joblib.load("models/sign_model.pkl")

    current_label = "-"
    prediction = "-"
    sample_count = 0

    status_message = ""
    status_time = 0

    while True:
        frame = camera.get_frame()

        if frame is None:
            break

        timestamp = int(time.time() * 1000)

        result = detector.detect(frame, timestamp)

        key = cv2.waitKey(1)

        # Default prediction when no hand is detected
        prediction = "-"

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]

            # Draw hand landmarks
            drawer.draw(frame, hand)

            # -----------------------------
            # AI Prediction
            # -----------------------------
            features = []

            for point in hand:
                features.extend([
                    point.x,
                    point.y,
                    point.z
                ])

            prediction = model.predict([features])[0]

            # -----------------------------
            # Label Selection
            # -----------------------------
            label = None

            if key == ord("1"):
                label = "A"
            elif key == ord("2"):
                label = "B"
            elif key == ord("3"):
                label = "C"
            elif key == ord("4"):
                label = "D"
            elif key == ord("5"):
                label = "E"

            if label:
                current_label = label
                sample_count = collector.get_sample_count(label)

            # -----------------------------
            # Save Sample
            # -----------------------------
            if key == ord(" "):
                if current_label != "-":
                    collector.save_sample(hand, current_label)
                    sample_count = collector.get_sample_count(current_label)

                    status_message = "Sample Saved!"
                    status_time = time.time()

            # Clear status message after 1 second
            if status_message and (time.time() - status_time > 1):
                status_message = ""

        ui.draw(
            frame,
            hand_detected=bool(result.hand_landmarks),
            current_label=current_label,
            sample_count=sample_count,
            prediction=prediction,
            status_message=status_message,
        )

        cv2.imshow("AI Sign Language Interpreter", frame)

        if key == ord("q") or key == 27:
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()