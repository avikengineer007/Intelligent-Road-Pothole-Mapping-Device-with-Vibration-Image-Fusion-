"""Spatio-temporal fusion of vision and vibration pothole detections."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from src.vibration.detector import VibrationEvent
from src.vision.detector import VisionDetection


@dataclass
class FusedEvent:
    timestamp: float
    event_type: str  # "confirmed", "vision_only", "vibration_only"
    confidence: float
    vision: Optional[VisionDetection] = None
    vibration: Optional[VibrationEvent] = None
    distance_m: float = 0.0
    speed_mps: float = 0.0


class FusionEngine:
    """Matches forward-looking vision detections with delayed wheel impact events."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.time_tol = float(cfg.get("time_tolerance_sec", 0.45))
        self.min_speed_mps = float(cfg.get("min_speed_mps", 1.5))
        self.vision_weight = float(cfg.get("vision_weight", 0.55))
        self.vibration_weight = float(cfg.get("vibration_weight", 0.45))

    def fuse(
        self,
        vision_dets: Sequence[VisionDetection],
        vib_events: Sequence[VibrationEvent],
        speed_mps: float,
    ) -> List[FusedEvent]:
        fused: List[FusedEvent] = []
        used_vib = set()

        for v_det in vision_dets:
            best_idx: Optional[int] = None
            best_dt = self.time_tol + 1.0

            if speed_mps >= self.min_speed_mps:
                t_expected = v_det.timestamp + (v_det.distance_m / speed_mps)
                for idx, vib in enumerate(vib_events):
                    if idx in used_vib:
                        continue
                    dt = abs(vib.timestamp - t_expected)
                    if dt <= self.time_tol and dt < best_dt:
                        best_dt = dt
                        best_idx = idx

            if best_idx is not None:
                used_vib.add(best_idx)
                vib = vib_events[best_idx]
                conf = (
                    self.vision_weight * v_det.confidence
                    + self.vibration_weight * vib.confidence
                )
                fused.append(
                    FusedEvent(
                        timestamp=vib.timestamp,
                        event_type="confirmed",
                        confidence=min(1.0, conf),
                        vision=v_det,
                        vibration=vib,
                        distance_m=0.0,  # already at wheel impact
                        speed_mps=speed_mps,
                    )
                )
            else:
                # Keep vision_only: wheels may have missed the pothole
                fused.append(
                    FusedEvent(
                        timestamp=v_det.timestamp,
                        event_type="vision_only",
                        confidence=v_det.confidence,
                        vision=v_det,
                        vibration=None,
                        distance_m=v_det.distance_m,
                        speed_mps=speed_mps,
                    )
                )

        for idx, vib in enumerate(vib_events):
            if idx not in used_vib:
                fused.append(
                    FusedEvent(
                        timestamp=vib.timestamp,
                        event_type="vibration_only",
                        confidence=vib.confidence,
                        vision=None,
                        vibration=vib,
                        distance_m=0.0,
                        speed_mps=vib.speed_mps,
                    )
                )

        fused.sort(key=lambda e: e.timestamp)
        return fused
