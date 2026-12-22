"""Unit tests for Module 2: Vibration calibration, filtering, and detection."""

import math
import numpy as np

from src.config import load_config
from src.sensors.base import IMUData
from src.vibration import (
    VibrationDetector,
    apply_rotation,
    compute_tilt_rotation_matrix,
    extract_window_features,
    highpass_filter,
)


def test_tilt_calibration_aligns_gravity_to_z():
    # Simulate sensor tilted by 15 degrees around Y axis
    theta = math.radians(15.0)
    gx = 9.81 * math.sin(theta)
    gz = 9.81 * math.cos(theta)
    samples = [
        IMUData(timestamp=i * 0.01, ax=gx, ay=0.0, az=gz, gx=0, gy=0, gz=0)
        for i in range(100)
    ]
    rot = compute_tilt_rotation_matrix(samples)
    aligned = apply_rotation(samples, rot)
    mean_aligned = aligned.mean(axis=0)
    assert np.allclose(mean_aligned, [0.0, 0.0, 9.81], atol=1e-3)


def test_highpass_filter_removes_dc_and_preserves_impulse():
    fs = 150.0
    t = np.arange(0, 2.0, 1.0 / fs)
    # 9.81 DC + 10 Hz impulse
    sig = 9.81 + 8.0 * np.exp(-((t - 1.0) ** 2) / (2 * 0.015 ** 2))
    hp = highpass_filter(sig, sample_rate_hz=fs, cutoff_hz=1.5, order=2)
    assert abs(np.mean(hp)) < 0.2
    assert np.max(np.abs(hp)) > 5.0


def test_vibration_detector_detects_pothole_impulse_and_respects_speed():
    cfg = load_config("config.yaml")
    fs = 150.0
    samples = []
    for i in range(300):
        t = i / fs
        # Sharp pothole impulse at t=1.0s
        impulse = 10.0 if abs(t - 1.0) < 0.02 else 0.0
        samples.append(IMUData(timestamp=t, ax=0.0, ay=0.0, az=9.81 + impulse, gx=0, gy=0, gz=0))

    rot = np.eye(3)
    detector = VibrationDetector(cfg["vibration"], sample_rate_hz=fs)
    # Below min speed -> no detection
    assert detector.detect(samples, rot, speed_mps=0.5) == []

    # Normal driving speed -> 1 detection
    events = detector.detect(samples, rot, speed_mps=8.0)
    assert len(events) == 1
    assert abs(events[0].timestamp - 1.0) < 0.15
    assert events[0].peak_mps2 > 5.0
