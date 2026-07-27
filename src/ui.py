import cv2


class UI:

    def draw(
        self,
        frame,
        hand_detected,
        current_label,
        sample_count,
        prediction,
        status_message,
    ):

        status = "Hand Detected" if hand_detected else "No Hand"

        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if hand_detected else (0, 0, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Label : {current_label}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Samples : {sample_count}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Prediction : {prediction}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            "1=A 2=B 3=C 4=D 5=E   Q=Quit",
            (10, frame.shape[0]-20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2,
        )
        if status_message:

            cv2.putText(
                frame,
                status_message,
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
        )