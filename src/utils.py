import string


LETTERS = list(string.ascii_uppercase)
FEATURES_PER_SAMPLE = 63


def landmarks_to_features(landmarks):
    """Flatten 21 hand landmarks into 63 values (x, y, z per point)."""
    features = []

    for point in landmarks:
        features.extend([
            point.x,
            point.y,
            point.z,
        ])

    return features
