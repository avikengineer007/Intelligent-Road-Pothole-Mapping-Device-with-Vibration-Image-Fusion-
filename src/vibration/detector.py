"""Speed-aware vibration pothole detector with optional Random Forest classifier."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import joblib
import numpy as np

from src.sensors.base import IMUData
from .calibration import apply_rotation
from .filter import VibrationFeatures, extract_window_features, highpass_filter


@dataclass
class VibrationEvent:
    timestamp: float
    peak_mps2: float
    rms_mps2: float
    peak_to_peak_mps2: float
    crest_factor: float
    speed_mps: float
    confidence: float
    label: str = "pothole"


class VibrationDetector:
    """Detect pothole impacts from calibrated IMU streams."""

    def __init__(self, cfg: Dict[str, Any], sample_rate_hz: float = 150.0) -> None:
        self.sample_rate_hz = float(sample_rate_hz)
        self.cutoff_hz = float(cfg.get("highpass_cutoff_hz", 1.5))
        self.order = int(cfg.get("highpass_order", 2))
        self.window_size = int(cfg.get("window_size_samples", 30))
        self.window_step = int(cfg.get("window_step_samples", 15))
        self.min_speed_mps = float(cfg.get("min_speed_mps", 1.5))
        self.base_thresh = float(cfg.get("base_peak_threshold_mps2", 3.5))
        self.speed_gain = float(cfg.get("speed_gain_mps2_per_mps", 0.25))
        self.crest_thresh = float(cfg.get("crest_factor_threshold", 2.8))
        self.cooldown_sec = float(cfg.get("cooldown_sec", 0.6))
        self.use_rf = bool(cfg.get("use_rf_classifier", False))
        self._rf_model = None
        if self.use_rf:
            model_path = Path(cfg.get("rf_model_path", "models/vibration_rf.joblib"))
            if model_path.exists():
                self._rf_model = joblib.load(model_path)
        self._last_event_ts = -1e9

    def adaptive_threshold(self, speed_mps: float) -> float:
        return self.base_thresh + self.speed_gain * max(0.0, speed_mps)

    def detect(
        self,
        samples: Sequence[IMUData],
        rot_matrix: np.ndarray,
        speed_mps: float,
    ) -> List[VibrationEvent]:
        if speed_mps < self.min_speed_mps or len(samples) < self.window_size:
            return []

        aligned = apply_rotation(samples, rot_matrix)
        az_hp = highpass_filter(
            aligned[:, 2],
            sample_rate_hz=self.sample_rate_hz,
            cutoff_hz=self.cutoff_hz,
            order=self.order,
        )

        thresh = self.adaptive_threshold(speed_mps)
        events: List[VibrationEvent] = []

        for start in range(0, len(az_hp) - self.window_size + 1, self.window_step):
            end = start + self.window_size
            win = az_hp[start:end]
            mid_ts = samples[start + self.window_size // 2].timestamp
            if mid_ts - self._last_event_ts < self.cooldown_sec:
                continue

            feats: VibrationFeatures = extract_window_features(win, mid_ts)
            if feats.peak < thresh or feats.crest_factor < self.crest_thresh:
                continue

            label = "pothole"
            conf = min(1.0, 0.5 + 0.5 * (feats.peak - thresh) / max(thresh, 1e-6))

            if self._rf_model is not None:
                x = np.array(
                    [[feats.peak, feats.rms, feats.peak_to_peak, feats.crest_factor, speed_mps]]
                )
                pred = str(self._rf_model.predict(x)[0])
                if pred != "pothole":
                    continue
                if hasattr(self._rf_model, "predict_proba"):
                    classes = list(self._rf_model.classes_)
                    conf = float(self._rf_model.predict_proba(x)[0][classes.index("pothole")])

            self._last_event_ts = mid_ts
            events.append(
                VibrationEvent(
                    timestamp=mid_ts,
                    peak_mps2=feats.peak,
                    rms_mps2=feats.rms,
                    peak_to_peak_mps2=feats.peak_to_peak,
                    crest_factor=feats.crest_factor,
                    speed_mps=speed_mps,
                    confidence=conf,
                    label=label,
                )
            )
        return events
