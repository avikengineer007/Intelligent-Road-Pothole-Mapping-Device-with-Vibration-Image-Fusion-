"""Unit tests for Module 5 & 6: Localization, deduplication, and severity."""

from src.config import load_config
from src.fusion.engine import FusedEvent
from src.localization import deduplicate_events, haversine_distance_m, interpolate_gps
from src.sensors.base import GPSData
from src.severity import SeverityScorer
from src.vibration.detector import VibrationEvent
from src.vision.detector import VisionDetection


def test_gps_interpolation_and_lookahead_offset():
    samples = [
        GPSData(timestamp=10.0, latitude=12.9700, longitude=77.5900, speed_mps=10.0, bearing_deg=0.0, fix_valid=True),
        GPSData(timestamp=11.0, latitude=12.9701, longitude=77.5900, speed_mps=10.0, bearing_deg=0.0, fix_valid=True),
    ]
    pt = interpolate_gps(samples, target_ts=10.5, lookahead_m=5.0)
    assert pt is not None
    assert not pt.poor_fix
    # Midpoint is 12.97005, plus 5m north (~0.000045 deg)
    assert pt.latitude > 12.97008


def test_deduplication_merges_within_radius():
    events = [
        {"latitude": 12.97160, "longitude": 77.59460, "confidence": 0.6},
        {"latitude": 12.97161, "longitude": 77.59461, "confidence": 0.9},  # ~1.5m away
        {"latitude": 12.97200, "longitude": 77.59500, "confidence": 0.7},  # >50m away
    ]
    deduped = deduplicate_events(events, radius_m=5.0)
    assert len(deduped) == 2
    assert deduped[0]["confidence"] == 0.9
    assert haversine_distance_m(12.97160, 77.59460, 12.97161, 77.59461) < 5.0


def test_severity_scorer_levels():
    cfg = load_config("config.yaml")
    scorer = SeverityScorer(cfg["severity"])

    low_ev = FusedEvent(
        timestamp=1.0,
        event_type="vibration_only",
        confidence=0.6,
        vibration=VibrationEvent(1.0, peak_mps2=3.0, rms_mps2=1.0, peak_to_peak_mps2=5.0, crest_factor=3.0, speed_mps=8.0, confidence=0.6),
        speed_mps=8.0,
    )
    high_ev = FusedEvent(
        timestamp=2.0,
        event_type="confirmed",
        confidence=0.9,
        vision=VisionDetection(2.0, (0, 0, 200, 200), 0.9, 4.0, area_ratio=0.09),
        vibration=VibrationEvent(2.0, peak_mps2=16.0, rms_mps2=5.0, peak_to_peak_mps2=25.0, crest_factor=3.2, speed_mps=8.0, confidence=0.9),
        speed_mps=8.0,
    )
    assert scorer.score(low_ev) == "low"
    assert scorer.score(high_ev) == "high"
