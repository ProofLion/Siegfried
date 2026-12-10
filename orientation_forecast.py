"""Forecast orientation using scalar-first unit quaternions and NumPy."""

import numpy as np


# The shortest rotation becomes ambiguous where the relative scalar reaches zero.
HALF_TURN_TOLERANCE = 1e-6


def _unit_quaternions(values):
    quaternions = np.asarray(values, dtype=float)
    if not quaternions.ndim or quaternions.shape[-1] != 4 or not np.isfinite(quaternions).all():
        raise ValueError("Orientation requires finite four-component quaternions.")
    scale = np.max(np.abs(quaternions), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("A zero quaternion has no orientation.")
    scaled = quaternions / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


def _history(values, min_length):
    quaternions = _unit_quaternions(values)
    if quaternions.ndim != 2 or len(quaternions) < min_length:
        raise ValueError(f"Orientation forecast needs at least {min_length} observations.")
    return quaternions


def _conjugate(quaternions):
    return quaternions * (1, -1, -1, -1)


def _multiply(left, right):
    left_scalar, left_vector = left[..., :1], left[..., 1:]
    right_scalar, right_vector = right[..., :1], right[..., 1:]
    scalar = left_scalar * right_scalar - np.sum(left_vector * right_vector, axis=-1, keepdims=True)
    vector = left_scalar * right_vector + right_scalar * left_vector + np.cross(left_vector, right_vector)
    return np.concatenate((scalar, vector), axis=-1)


def _principal(quaternions):
    return np.where(quaternions[..., :1] < 0, -quaternions, quaternions)


def _rotation_vectors(principal_quaternions):
    vectors = principal_quaternions[..., 1:]
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    angles = 2 * np.arctan2(lengths, principal_quaternions[..., :1])
    scales = np.divide(angles, lengths, out=np.full_like(angles, 2), where=lengths > 0)
    return vectors * scales


def _advance(anchor, rotation_vector):
    angle = np.linalg.norm(rotation_vector)
    vector = 0.5 * np.sinc(angle / (2 * np.pi)) * rotation_vector
    increment = np.concatenate(([np.cos(angle / 2)], vector))
    return _principal(_unit_quaternions(_multiply(anchor, increment)))


def predict_gdf(history, steps_ahead, dt_seconds, *, rotation_vector_forecast):
    """Forecast three local rotation-vector coordinates with the position GDF."""
    quaternions = _history(history, 3)
    anchor = quaternions[-1]
    relative = _principal(_unit_quaternions(_multiply(_conjugate(anchor), quaternions)))
    adjacent_dots = np.sum(relative[1:] * relative[:-1], axis=-1)
    if np.any(relative[:, 0] <= HALF_TURN_TOLERANCE) or np.any(adjacent_dots <= HALF_TURN_TOLERANCE):
        raise ValueError("Observed orientations cross or reach the boundary of the local rotation chart.")
    tangent_history = _rotation_vectors(relative)
    if not np.any(tangent_history):
        return _principal(anchor)

    prediction = np.asarray(rotation_vector_forecast(tangent_history, steps_ahead, dt_seconds), dtype=float)
    if prediction.shape != (3,) or not np.isfinite(prediction).all():
        raise ValueError("Expected a finite three-component rotation-vector forecast.")
    if np.linalg.norm(prediction) >= np.pi:
        raise ValueError("Predicted rotation leaves the local rotation chart.")
    return _advance(anchor, prediction)


def predict_persistence(history, steps_ahead, dt_seconds):
    """Hold the latest orientation."""
    return _principal(_history(history, 1)[-1])


def predict_angular_velocity(history, steps_ahead, dt_seconds):
    """Apply the mean shortest rotation per frame for the requested horizon."""
    quaternions = _history(history, 2)
    increments = _principal(_unit_quaternions(
        _multiply(_conjugate(quaternions[:-1]), quaternions[1:])
    ))
    if np.any(increments[:, 0] <= HALF_TURN_TOLERANCE):
        raise ValueError("An observed frame-to-frame rotation has an ambiguous half-turn.")
    average_increment = _rotation_vectors(increments).mean(axis=0)
    return _advance(quaternions[-1], steps_ahead * average_increment)
