"""Unit tests for Module 3: Vision distance estimation and detector."""

import numpy as np
from src.config import load_config
from src.vision import VisionDetector, estimate_lookahead_distance


def test_lookahead_distance_increases_near_horizon():
    # Lower y2 (closer to horizon) -> further distance
    d_near = estimate_lookahead_distance(
        (200, 350, 300, 440), frame_height=480, mount_height_m=1.15, pitch_deg=18.0, vfov_deg=48.8
    )
    d_far = estimate_lookahead_distance(
        (200, 240, 300, 280), frame_height=480, mount_height_m=1.15, pitch_deg=18.0, vfov_deg=48.8
    )
    assert 0.5 < d_near < d_far < 40.0


def test_vision_detector_simulate_returns_list():
    cfg = load_config("config.yaml")
    det = VisionDetector(cfg["vision"], cfg["sensors"]["camera"], simulate=True)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert det.detect(frame, timestamp=1.0) == []
