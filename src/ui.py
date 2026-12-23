import cv2


class UI:

    def _put(self, frame, text, y, color, scale=0.7, thickness=2):
        cv2.putText(
            frame,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
        )

    def _wrap(self, words, max_chars):
        lines = []
        current = ""

        for word in words:
            candidate = word if not current else current + " " + word

            if len(candidate) > max_chars and current:
                lines.append(current)
                current = word
            else:
                current = candidate

        if current:
            lines.append(current)

        return lines

    def draw(
        self,
        frame,
        hand_detected,
        current_label,
        sample_count,
        prediction,
        confidence,
        phrase,
        status_message,
        missing_letters,
        model_ready,
    ):

        status = "Hand Detected" if hand_detected else "No Hand"

        self._put(
            frame,
            status,
            30,
            (0, 255, 0) if hand_detected else (0, 0, 255),
        )

        self._put(
            frame,
            f"Label : {current_label}    Samples : {sample_count}",
            60,
            (255, 255, 255),
        )

        if not model_ready:
            prediction_text = "Prediction : - (no model)"
        elif prediction:
            prediction_text = (
                f"Prediction : {prediction} ({int(round(confidence * 100))}%)"
            )
        elif confidence > 0:
            prediction_text = (
                f"Prediction : - (best {int(round(confidence * 100))}%)"
            )
        else:
            prediction_text = "Prediction : -"

        self._put(frame, prediction_text, 90, (0, 255, 255))

        phrase_text = phrase if phrase else "(empty)"
        self._put(frame, f"Phrase : {phrase_text}", 120, (255, 255, 255))

        if status_message:
            self._put(frame, status_message, 150, (0, 255, 0), scale=0.55)

        if missing_letters:
            max_chars = max(20, int(frame.shape[1] / 12))
            lines = self._wrap(missing_letters, max_chars - 17)
            y = 185

            for index, line in enumerate(lines):
                prefix = "Missing: " if index == 0 else "         "
                self._put(
                    frame,
                    prefix + line,
                    y,
                    (0, 165, 255),
                    scale=0.55,
                    thickness=1,
                )
                y += 22

        height = frame.shape[0]

        self._put(
            frame,
            "A-Z: label  Tab: next missing  Space: save  Bksp: delete  ESC: quit",
            height - 15,
            (200, 200, 200),
            scale=0.5,
            thickness=1,
        )
