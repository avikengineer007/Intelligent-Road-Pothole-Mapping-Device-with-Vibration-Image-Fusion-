"""Monocular camera look-ahead distance estimation from flat-ground geometry."""

import math
from typing import Tuple


def estimate_lookahead_distance(
    bbox_xyxy: Tuple[float, float, float, float],
    frame_height: int,
    mount_height_m: float,
    pitch_deg: float,
    vfov_deg: float,
) -> float:
    """Estimate ground distance (meters) from camera to the bottom edge of a pothole bbox.

    Uses pinhole flat-ground projection:
      angle_below_horizon = pitch_deg + (y_norm - 0.5) * vfov_deg
      distance = mount_height_m / tan(angle_below_horizon)
    """
    _, _, _, y2 = bbox_xyxy
    y_norm = min(max(y2 / max(frame_height, 1), 0.0), 1.0)
    angle_deg = pitch_deg + (y_norm - 0.5) * vfov_deg
    # Clamp to avoid division by zero near or above horizon
    angle_deg = max(angle_deg, 2.0)
    return float(mount_height_m / math.tan(math.radians(angle_deg)))
