"""Store any number of named polygonal zones for each camera or video."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from shapely.geometry import Polygon


@dataclass(frozen=True)
class Zone:
    zone_id: str
    resolution: tuple[int, int]
    polygon: list[list[float]]

    def validate(self) -> None:
        w, h = self.resolution
        if w <= 0 or h <= 0:
            raise ValueError("Zone resolution must be positive")
        if not self.zone_id or len(self.polygon) < 3:
            raise ValueError("Zone requires an ID and at least three vertices")
        for p in self.polygon:
            if len(p) != 2 or not all(isfinite(float(v)) for v in p):
                raise ValueError("Invalid zone vertex")
            x, y = map(float, p)
            if not 0 <= x <= w or not 0 <= y <= h:
                raise ValueError(f"Zone vertex outside {w}x{h} frame: {p}")
        shape = Polygon(self.polygon)
        if not shape.is_valid or shape.area <= 0:
            raise ValueError("Zone polygon is self-intersecting, degenerate, or invalid")


def _check_zones(key: str, zones: list[Zone]) -> None:
    if not zones:
        raise ValueError(f"Camera/video {key!r} needs at least one zone")
    ids = [zone.zone_id for zone in zones]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate zone IDs for {key!r}: {ids}")
    resolution = zones[0].resolution
    for zone in zones:
        zone.validate()
        if zone.resolution != resolution:
            raise ValueError(f"All zones for {key!r} must have the same frame resolution")


def load_zones(path: str | Path, zone_key: str | None = None) -> dict[str, list[Zone]]:
    """Return {camera_or_video_key: [Zone, ...]}.

    Accepts the original notebook zones.json format (with a single zone) and
    the exact same format with multiple entries in each `zones` list.
    """
    content = Path(path).read_text(encoding="utf-8-sig").strip()
    raw = json.loads(content) if content else {}

    if not raw and zone_key is None:
        return {}
    
    if not isinstance(raw, dict):
        raise ValueError("zones.json must contain a mapping")
     
    result = {}
    for key, value in raw.items():
        if zone_key is not None and key != zone_key:
            continue
        resolution = tuple(map(int, value["resolution"]))
        zones = [
            Zone(str(entry["zone_id"]), resolution,
                 [[float(x), float(y)] for x, y in entry["polygon"]])
            for entry in value["zones"]
        ]
        _check_zones(key, zones)
        result[key] = zones
    if not result:
        raise ValueError(f"Zone key {zone_key!r} not found in {path}")
    return result


def save_zone(path: str | Path, key: str, zone: Zone) -> None:
    """Add a zone, or update an existing zone_id, preserving every other zone/camera."""
    if not key:
        raise ValueError("Camera/video key cannot be blank")
    zone.validate()
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    camera_config = data.get(key)
    if camera_config is None:
        camera_config = {"resolution": list(zone.resolution), "zones": []}
    elif tuple(camera_config["resolution"]) != zone.resolution:
        raise ValueError(f"New zone resolution differs from existing zones for {key!r}")
    entries = list(camera_config["zones"])
    updated = {"zone_id": zone.zone_id, "polygon": zone.polygon}
    for i, entry in enumerate(entries):
        if entry["zone_id"] == zone.zone_id:
            entries[i] = updated
            break
    else:
        entries.append(updated)
    camera_config["zones"] = entries
    data[key] = camera_config
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
