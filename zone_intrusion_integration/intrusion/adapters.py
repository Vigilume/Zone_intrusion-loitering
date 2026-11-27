"""Interface adapter for Vigilume/visual-perception JSONL schema v1.0."""

import json
import math
from pathlib import Path


def adapt_perception_frame(record: dict) -> dict:
    """Convert one v1.0 frame record to the Event Engine's minimal message.

    Untracked people cannot have reliable temporal state and are omitted.
    Explicitly skipped frames are represented by an empty track list.
    This does NOT treat missing detection as physical exit.
    """
    if record.get("schema_version") != "1.0":
        raise ValueError(f"Unsupported perception schema_version: {record.get('schema_version')}")
    
    status = record.get("status")

    if status not in ("processed", "skipped"):
        raise ValueError(f"Unknown frame status: {status!r}")
    
    camera_id = record["camera_id"]
    frame_id = record["frame_id"]
    timestamp = record["timestamp"]
    resolution = record["frame_size"]

    if (not isinstance(camera_id, str) or not camera_id or
        not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id < 0 or
        not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or
        len(resolution) != 2 or not all(isinstance(k, int) and k > 0 for k in resolution)):
        raise ValueError("Invalid camera/frame/timestamp/frame_size fields")
    
    tracks = []
    untracked_count = 0
    people = record["people"]
    if status == "skipped" and people:
        raise ValueError("Skipped frames must not contain people")
    
    for person in people:
        if person["class_id"] != 0:
            raise ValueError("The people array must contain only COCO class 0")
        
        track_id = person["track_id"]
        if track_id is None:
            untracked_count += 1
            continue

        if not isinstance(track_id, int) or isinstance(track_id, bool):
            raise ValueError(f"Invalid track_id {track_id!r}")
        
        tracks.append({"track_id": track_id, "class_id": 0, "bbox": person["xyxy"]})
    return {"camera_id": camera_id, "frame_id": frame_id,
            "timestamp": float(timestamp), "frame_size": tuple(resolution),
            "status": status, "tracks": tracks, "untracked_people": untracked_count}


def iter_perception_jsonl(path: str | Path):
    """Read one record per line without keeping the whole recording in RAM."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record at line {line_number}")
            try:
                record = json.loads(line)
                yield adapt_perception_frame(record)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Invalid Perception JSONL line {line_number}: {exc}") from exc
