"""Sensor data structures and status definitions."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class FrameData:
    timestamp: float  # time.monotonic()
    frame: np.ndarray  # BGR uint8 image
    frame_id: int = 0


@dataclass
class IMUData:
    timestamp: float  # time.monotonic()
    ax: float  # m/s^2
    ay: float  # m/s^2
    az: float  # m/s^2
    gx: float  # deg/s
    gy: float  # deg/s
    gz: float  # deg/s


@dataclass
class GPSData:
    timestamp: float  # time.monotonic()
    latitude: float
    longitude: float
    speed_mps: float
    bearing_deg: float = 0.0
    satellites: int = 0
    hdop: float = 99.9
    fix_valid: bool = False


@dataclass
class SensorStatus:
    name: str
    running: bool = False
    healthy: bool = True
    last_error: Optional[str] = None
    last_timestamp: float = 0.0
    sample_count: int = 0
