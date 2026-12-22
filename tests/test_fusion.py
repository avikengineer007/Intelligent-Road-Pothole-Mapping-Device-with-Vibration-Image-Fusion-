"""Unit tests for Module 4: Spatio-temporal fusion."""

from src.config import load_config
from src.fusion import FusionEngine
from src.vibration.detector import VibrationEvent
from src.vision.detector import VisionDetection


def test_fusion_confirms_aligned_vision_and_vibration():
    cfg = load_config("config.yaml")
    engine = FusionEngine(cfg["fusion"])

    # Pothole seen 5.0m ahead at t=10.0s, vehicle at 10.0 m/s -> impact at t=10.5s
    v_det = VisionDetection(
        timestamp=10.0,
        bbox_xyxy=(100, 300, 200, 380),
        confidence=0.8,
        distance_m=5.0,
        area_ratio=0.02,
    )
    vib = VibrationEvent(
        timestamp=10.55,
        peak_mps2=9.0,
        rms_mps2=3.0,
        peak_to_peak_mps2=14.0,
        crest_factor=3.0,
        speed_mps=10.0,
        confidence=0.7,
    )
    fused = engine.fuse([v_det], [vib], speed_mps=10.0)
    assert len(fused) == 1
    assert fused[0].event_type == "confirmed"
    assert abs(fused[0].confidence - (0.55 * 0.8 + 0.45 * 0.7)) < 1e-6


def test_fusion_keeps_vision_only_when_wheels_miss():
    cfg = load_config("config.yaml")
    engine = FusionEngine(cfg["fusion"])
    v_det = VisionDetection(
        timestamp=10.0,
        bbox_xyxy=(100, 300, 200, 380),
        confidence=0.75,
        distance_m=5.0,
        area_ratio=0.02,
    )
    fused = engine.fuse([v_det], [], speed_mps=10.0)
    assert len(fused) == 1
    assert fused[0].event_type == "vision_only"
    assert fused[0].confidence == 0.75


def test_fusion_keeps_vibration_only_when_unseen():
    cfg = load_config("config.yaml")
    engine = FusionEngine(cfg["fusion"])
    vib = VibrationEvent(
        timestamp=12.0,
        peak_mps2=8.0,
        rms_mps2=2.5,
        peak_to_peak_mps2=12.0,
        crest_factor=3.2,
        speed_mps=8.0,
        confidence=0.65,
    )
    fused = engine.fuse([], [vib], speed_mps=8.0)
    assert len(fused) == 1
    assert fused[0].event_type == "vibration_only"
