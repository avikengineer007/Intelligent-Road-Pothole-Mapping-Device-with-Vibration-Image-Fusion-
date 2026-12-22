"""Startup gravity and mounting tilt calibration for MPU6050."""

from typing import Sequence
import numpy as np

from src.sensors.base import IMUData


def compute_tilt_rotation_matrix(samples: Sequence[IMUData]) -> np.ndarray:
    """Compute a 3x3 rotation matrix aligning the mean resting accel vector to +Z.

    Assumes the vehicle is stationary during calibration so the mean acceleration
    vector equals gravity in the sensor frame.
    """
    if not samples:
        raise ValueError("Calibration requires at least one IMU sample.")

    accel = np.array([[s.ax, s.ay, s.az] for s in samples], dtype=np.float64)
    mean_vec = accel.mean(axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm < 1e-6:
        raise ValueError("Mean acceleration magnitude is near zero; cannot calibrate.")

    v = mean_vec / norm
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    cross = np.cross(v, target)
    dot = float(np.clip(np.dot(v, target), -1.0, 1.0))

    if np.linalg.norm(cross) < 1e-8:
        return np.eye(3, dtype=np.float64) if dot > 0 else np.diag([1.0, -1.0, -1.0])

    k = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3, dtype=np.float64) + k + (k @ k) * (1.0 / (1.0 + dot))
    return rot


def apply_rotation(samples: Sequence[IMUData], rot: np.ndarray) -> np.ndarray:
    """Rotate (N, 3) accelerometer samples into the vehicle-aligned frame."""
    accel = np.array([[s.ax, s.ay, s.az] for s in samples], dtype=np.float64)
    return accel @ rot.T
