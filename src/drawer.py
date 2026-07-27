import cv2

# Landmark connections (MediaPipe hand skeleton)
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]


class Drawer:

    def draw(self, frame, hand_landmarks):

        h, w, _ = frame.shape

        # Draw joints
        for landmark in hand_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)

            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # Draw bones
        for start, end in CONNECTIONS:

            x1 = int(hand_landmarks[start].x * w)
            y1 = int(hand_landmarks[start].y * h)

            x2 = int(hand_landmarks[end].x * w)
            y2 = int(hand_landmarks[end].y * h)

            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        return frame