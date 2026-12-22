"""GPS interpolation, look-ahead offset correction, fix quality, and deduplication."""

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

from src.sensors.base import GPSData

EARTH_RADIUS_M = 6371000.0


@dataclass
class LocalizedPoint:
    latitude: float
    longitude: float
    speed_mps: float
    bearing_deg: float
    poor_fix: bool


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 coordinates in meters."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def offset_position(
    lat: float, lon: float, distance_m: float, bearing_deg: float
) -> Tuple[float, float]:
    """Shift (lat, lon) forward by distance_m along bearing_deg."""
    if abs(distance_m) < 1e-6:
        return lat, lon
    ang_dist = distance_m / EARTH_RADIUS_M
    brng = math.radians(bearing_deg)
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)

    lat2 = math.asin(
        math.sin(lat1) * math.cos(ang_dist)
        + math.cos(lat1) * math.sin(ang_dist) * math.cos(brng)
    )
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(ang_dist) * math.cos(lat1),
        math.cos(ang_dist) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), math.degrees(lon2)


def interpolate_gps(
    gps_samples: Sequence[GPSData], target_ts: float, lookahead_m: float = 0.0
) -> Optional[LocalizedPoint]:
    """Interpolate GPS position to target_ts and apply look-ahead distance offset."""
    if not gps_samples:
        return None

    ordered = sorted(gps_samples, key=lambda g: g.timestamp)
    if target_ts <= ordered[0].timestamp:
        g = ordered[0]
        lat, lon = offset_position(g.latitude, g.longitude, lookahead_m, g.bearing_deg)
        return LocalizedPoint(lat, lon, g.speed_mps, g.bearing_deg, not g.fix_valid)
    if target_ts >= ordered[-1].timestamp:
        g = ordered[-1]
        lat, lon = offset_position(g.latitude, g.longitude, lookahead_m, g.bearing_deg)
        return LocalizedPoint(lat, lon, g.speed_mps, g.bearing_deg, not g.fix_valid)

    for i in range(len(ordered) - 1):
        g0, g1 = ordered[i], ordered[i + 1]
        if g0.timestamp <= target_ts <= g1.timestamp:
            dt = g1.timestamp - g0.timestamp
            alpha = (target_ts - g0.timestamp) / dt if dt > 1e-9 else 0.0
            lat = g0.latitude + alpha * (g1.latitude - g0.latitude)
            lon = g0.longitude + alpha * (g1.longitude - g0.longitude)
            speed = g0.speed_mps + alpha * (g1.speed_mps - g0.speed_mps)
            bearing = g0.bearing_deg
            poor_fix = not (g0.fix_valid and g1.fix_valid)
            lat, lon = offset_position(lat, lon, lookahead_m, bearing)
            return LocalizedPoint(lat, lon, speed, bearing, poor_fix)
    return None


def deduplicate_events(
    events: Sequence[dict], radius_m: float = 5.0
) -> List[dict]:
    """Merge repeat detections within radius_m, keeping the highest-confidence record."""
    kept: List[dict] = []
    for ev in events:
        merged = False
        for idx, existing in enumerate(kept):
            dist = haversine_distance_m(
                ev["latitude"], ev["longitude"], existing["latitude"], existing["longitude"]
            )
            if dist <= radius_m:
                if ev.get("confidence", 0.0) > existing.get("confidence", 0.0):
                    kept[idx] = ev
                merged = True
                break
        if not merged:
            kept.append(ev)
    return kept
