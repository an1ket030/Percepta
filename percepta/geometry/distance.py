"""Approximate monocular pinhole distance estimation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DistanceEstimate:
    distance_m: float | None
    status: str


def estimate_distance(focal_length_px: float, object_height_m: float, box_height_px: float,
                      *, min_box_height_px: float = 4.0) -> DistanceEstimate:
    """Estimate Z=fH/h. This is a geometric approximation, not sensor-grade depth."""
    values = (focal_length_px, object_height_m, box_height_px, min_box_height_px)
    if any(not isinstance(v, (int, float)) for v in values):
        return DistanceEstimate(None, "invalid_dimensions")
    if focal_length_px <= 0 or object_height_m <= 0 or min_box_height_px <= 0:
        return DistanceEstimate(None, "invalid_dimensions")
    if box_height_px < min_box_height_px:
        return DistanceEstimate(None, "box_too_small")
    distance = focal_length_px * object_height_m / box_height_px
    if distance <= 0:
        return DistanceEstimate(None, "invalid_dimensions")
    return DistanceEstimate(float(distance), "ok")
