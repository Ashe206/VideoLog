# zones/geometry.py
import cv2
import numpy as np
from shapely.geometry import Polygon, Point


def is_in_zone(bbox, zone_coordinates):
    """
    Checks if a target's bounding box is inside a polygon zone.
    Uses the bottom-center of the bbox ((x1 + x2) / 2, y2) representing feet placement.

    zone_coordinates: List of (x, y) tuples forming the polygon outline.
    """
    if not zone_coordinates or len(zone_coordinates) < 3:
        return False

    x1, y1, x2, y2 = bbox

    # Calculate feet on the ground coordinate
    feet_x = (x1 + x2) / 2.0
    feet_y = y2

    # Create geometric instances
    polygon = Polygon(zone_coordinates)
    point = Point(feet_x, feet_y)

    # Return true if point falls within polygon bounds
    return polygon.contains(point)


def is_in_ignore_zone(bbox, zones, frame_width, frame_height):
    """Checks whether a bbox's bottom-center point ((x1 + x2) / 2, y2) falls
    inside any zone with ``type == "ignore"`` using ``cv2.pointPolygonTest``.

    Zone coordinates are normalized to [0.0, 1.0] and scaled by
    (frame_width, frame_height) so they survive resolution changes.
    """
    if not zones or frame_width <= 0 or frame_height <= 0:
        return False

    x1, _y1, x2, y2 = bbox
    feet = (float((x1 + x2) / 2.0), float(y2))

    for zone in zones:
        if zone.get("type") != "ignore":
            continue
        points = zone.get("points") or []
        if len(points) < 3:
            continue
        scaled = np.array(
            [(float(px) * frame_width, float(py) * frame_height) for px, py in points],
            dtype=np.float32,
        )
        if cv2.pointPolygonTest(scaled, feet, False) >= 0:
            return True

    return False