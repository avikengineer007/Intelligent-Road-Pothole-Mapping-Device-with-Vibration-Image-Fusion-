"""Localization and spatial deduplication."""

from .geo import (
    LocalizedPoint,
    deduplicate_events,
    haversine_distance_m,
    interpolate_gps,
    offset_position,
)

__all__ = [
    "LocalizedPoint",
    "deduplicate_events",
    "haversine_distance_m",
    "interpolate_gps",
    "offset_position",
]
