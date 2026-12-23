import math
import string


LETTERS = list(string.ascii_uppercase)
FEATURES_PER_SAMPLE = 63


def normalize_features(features):
    """Center the hand on the wrist and scale it to unit hand size.

    Input and output are 63 values (x, y, z for 21 landmarks).
    Both training and live prediction use this function.
    """
    if len(features) != FEATURES_PER_SAMPLE:
        return list(features)

    points = [
        (features[index], features[index + 1], features[index + 2])
        for index in range(0, FEATURES_PER_SAMPLE, 3)
    ]

    wrist_x, wrist_y, wrist_z = points[0]

    centered = [
        (x - wrist_x, y - wrist_y, z - wrist_z)
        for x, y, z in points
    ]

    # Use the largest x/y distance from the wrist as the hand size.
    hand_size = max(
        math.sqrt(x * x + y * y)
        for x, y, z in centered
    )

    if hand_size < 1e-6:
        hand_size = 1.0

    normalized = []

    for x, y, z in centered:
        normalized.extend([
            x / hand_size,
            y / hand_size,
            z / hand_size,
        ])

    return normalized


def landmarks_to_features(landmarks):
    """Flatten 21 hand landmarks into 63 normalized values."""
    features = []

    for point in landmarks:
        features.extend([
            point.x,
            point.y,
            point.z,
        ])

    return normalize_features(features)
