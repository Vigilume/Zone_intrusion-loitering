"""Foot-point intrusion classification in original-frame pixel coordinates."""

from math import isfinite

def point_in_polygon(x: float, y: float, polygon: list[list[float]]) -> bool:
    """Ray casting; a point exactly on a polygon boundary counts as inside."""
    inside = False
    for i in range(len(polygon)):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % len(polygon)]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if (abs(cross) < 1e-7 and min(x1, x2) <= x <= max(x1, x2)
                and min(y1, y2) <= y <= max(y1, y2)):
            return True
        if (y1 > y) != (y2 > y):
            intersection = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < intersection:
                inside = not inside
    return inside


def bbox_foot_point(bbox) -> tuple[float, float]:
    """Return bottom-center (x, y) of a valid [x1,y1,x2,y2] box."""
    if len(bbox) != 4:
        raise ValueError("xyxy bounding box must contain four values")
    x1, y1, x2, y2 = map(float, bbox)
    if not all(map(isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid xyxy bbox: {bbox}")
    return (x1 + x2) / 2, y2


def classify_foot_point(bbox, polygon: list[list[float]]) -> bool:
    """Classify a person's foot point as inside or outside the specified zone."""
    return point_in_polygon(*bbox_foot_point(bbox), polygon)
