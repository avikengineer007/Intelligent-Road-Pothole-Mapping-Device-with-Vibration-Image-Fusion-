"""YOLOv8n pothole detector (NCNN / PyTorch via ultralytics, with simulation mode)."""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .distance import estimate_lookahead_distance

logger = logging.getLogger(__name__)


@dataclass
class VisionDetection:
    timestamp: float
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    distance_m: float
    area_ratio: float
    frame_id: int = 0


class VisionDetector:
    """Detects potholes (RDD2022 class D40) in camera frames."""

    def __init__(
        self,
        vision_cfg: Dict[str, Any],
        camera_cfg: Dict[str, Any],
        simulate: bool = False,
    ) -> None:
        self.ncnn_path = Path(vision_cfg.get("model_path", "models/pothole_yolov8n_ncnn_model"))
        self.pt_path = Path(vision_cfg.get("pt_model_path", "models/pothole_yolov8n.pt"))
        self.conf_thresh = float(vision_cfg.get("confidence_threshold", 0.35))
        self.iou_thresh = float(vision_cfg.get("iou_threshold", 0.45))
        self.target_class = int(vision_cfg.get("target_class_id", 0))
        self.min_box_area_px = int(vision_cfg.get("min_box_area_px", 400))

        self.mount_height_m = float(camera_cfg.get("mount_height_m", 1.15))
        self.pitch_deg = float(camera_cfg.get("pitch_deg", 18.0))
        self.vfov_deg = float(camera_cfg.get("vfov_deg", 48.8))

        self.simulate = simulate
        self._model = None

        if not self.simulate:
            self._load_model()

    def _load_model(self) -> None:
        from ultralytics import YOLO  # type: ignore

        if self.ncnn_path.exists():
            self._model = YOLO(str(self.ncnn_path), task="detect")
        elif self.pt_path.exists():
            self._model = YOLO(str(self.pt_path))
        else:
            logger.warning(
                "No trained pothole model found at %s or %s; vision detector will return empty.",
                self.ncnn_path,
                self.pt_path,
            )

    def detect(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_id: int = 0,
    ) -> List[VisionDetection]:
        h, w = frame.shape[:2]
        frame_area = float(max(h * w, 1))

        if self.simulate:
            # In simulation, callers or synthetic scenarios can inject detections;
            # default empty unless a dark pothole-like patch is drawn in the lower half.
            return []

        if self._model is None:
            return []

        results = self._model.predict(
            frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            classes=[self.target_class],
            verbose=False,
        )
        detections: List[VisionDetection] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                area_px = max(0.0, (x2 - x1) * (y2 - y1))
                if area_px < self.min_box_area_px:
                    continue
                conf = float(box.conf[0].item())
                dist_m = estimate_lookahead_distance(
                    (x1, y1, x2, y2),
                    frame_height=h,
                    mount_height_m=self.mount_height_m,
                    pitch_deg=self.pitch_deg,
                    vfov_deg=self.vfov_deg,
                )
                detections.append(
                    VisionDetection(
                        timestamp=timestamp,
                        bbox_xyxy=(x1, y1, x2, y2),
                        confidence=conf,
                        distance_m=dist_m,
                        area_ratio=area_px / frame_area,
                        frame_id=frame_id,
                    )
                )
        return detections
