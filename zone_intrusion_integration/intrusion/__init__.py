"""Foot-point Zone Intrusion: multi-zone and multi-camera Perception integration."""

from .engine import IntrusionEventEngine
from .bridge import PerceptionIntrusionBridge
from .zones import Zone, load_zones, save_zone
from .adapters import adapt_perception_frame, iter_perception_jsonl
from .geometry import point_in_polygon, bbox_foot_point, classify_foot_point

__all__ = ["IntrusionEventEngine", "PerceptionIntrusionBridge", "Zone",
           "load_zones", "save_zone", "adapt_perception_frame", "iter_perception_jsonl",
           "point_in_polygon", "bbox_foot_point", "classify_foot_point"]
