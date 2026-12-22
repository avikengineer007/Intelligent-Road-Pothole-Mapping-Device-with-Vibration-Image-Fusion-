"""Pothole severity scoring (low, medium, high)."""

from typing import Any, Dict
from src.fusion.engine import FusedEvent


class SeverityScorer:
    """Compute severity from speed-normalized impact strength and bbox area ratio."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.impact_weight = float(cfg.get("impact_weight", 0.6))
        self.area_weight = float(cfg.get("area_weight", 0.4))
        self.impact_ref = float(cfg.get("impact_ref_mps2", 15.0))
        self.area_ref = float(cfg.get("area_ref_ratio", 0.08))
        self.med_thresh = float(cfg.get("medium_threshold", 0.35))
        self.high_thresh = float(cfg.get("high_threshold", 0.70))

    def score(self, event: FusedEvent) -> str:
        norm_impact = 0.0
        if event.vibration is not None:
            speed_factor = max(1.0, event.speed_mps / 8.0)
            normalized_peak = event.vibration.peak_mps2 / speed_factor
            norm_impact = min(1.0, normalized_peak / max(self.impact_ref, 1e-6))

        norm_area = 0.0
        if event.vision is not None:
            norm_area = min(1.0, event.vision.area_ratio / max(self.area_ref, 1e-6))

        if event.vibration is not None and event.vision is not None:
            combined = self.impact_weight * norm_impact + self.area_weight * norm_area
        elif event.vibration is not None:
            combined = norm_impact
        else:
            combined = norm_area

        if combined >= self.high_thresh:
            return "high"
        if combined >= self.med_thresh:
            return "medium"
        return "low"
