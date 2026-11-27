"""Timestamp-window foot-point intrusion engine for multiple zones and cameras."""

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Optional

from .geometry import bbox_foot_point, point_in_polygon
from .zones import Zone, _check_zones


@dataclass
class TrackState:
    # None = unknown; True = confirmed inside; False = confirmed outside
    confirmed: Optional[bool] = None
    history: deque = field(default_factory=deque)  # (timestamp, frame_id, bool|None)
    last_seen: float = 0.0


class IntrusionEventEngine:
    """Process records from multiple cameras, with independent zones and track states.

    Uses foot-point ONLY. A confirmed outside -> inside transition generates
    one event per zone. Initial UNKNOWN -> inside does not generate an event.
    Every source frame (including skipped ones) must be represented per camera.
    Voting is per observation, not a time-weighted dwell measurement.
    """

    def __init__(self, zones_by_camera: dict[str, list[Zone] | Zone],
                 confirmation_seconds: float = 0.5, vote_threshold: float = 0.9):
        
        if not isfinite(confirmation_seconds) or confirmation_seconds <= 0:
            raise ValueError("confirmation_seconds must be a positive finite number")
        
        if not isfinite(vote_threshold) or not 0 < vote_threshold <= 1:
            raise ValueError("vote_threshold must be in (0, 1]")
        
        if not zones_by_camera:
            raise ValueError("Configure at least one camera with a zone")
        
        self.zones: dict[str, list[Zone]] = {}

        for camera, supplied in zones_by_camera.items():
            zones = [supplied] if isinstance(supplied, Zone) else list(supplied)
            _check_zones(camera, zones)
            self.zones[camera] = zones
        
        self.confirmation_seconds = float(confirmation_seconds)
        self.vote_threshold = float(vote_threshold)
        self.states: dict[tuple[str, str, int], TrackState] = {}
        self.last_frame: dict[str, int] = {}
        self.last_timestamp: dict[str, float] = {}

    def _prune(self, history: deque, now: float) -> None:
        cutoff = now - self.confirmation_seconds
        # Preserve the latest observation at/before cutoff for time coverage.
        while len(history) > 1 and history[1][0] <= cutoff:
            history.popleft()

    def _has_votes(self, history: deque, now: float, target: bool) -> bool:
        self._prune(history, now)
        cutoff = now - self.confirmation_seconds
        if not history or history[0][0] > cutoff:
            return False
        recent = [value for t, _, value in history if t >= cutoff]
        return (bool(recent) and recent[-1] is target and
                sum(value is target for value in recent) / len(recent) >= self.vote_threshold)

    def process_frame(self, message: dict) -> list[dict]:
        camera = message["camera_id"]
        frame_id = int(message["frame_id"])
        now = float(message["timestamp"])

        if camera not in self.zones:
            raise ValueError(f"Unknown camera {camera!r}: no zones configured")
        if not isfinite(now):
            raise ValueError("Timestamp must be finite")
        
        resolution = self.zones[camera][0].resolution
        if tuple(message["frame_size"]) != resolution:
            raise ValueError(f"Camera {camera}: frame size {message['frame_size']} != zone {resolution}")
        previous = self.last_frame.get(camera)

        if previous is not None and frame_id != previous + 1:
            raise ValueError(f"Camera {camera}: expected frame {previous + 1}, got {frame_id}. "
                             "Represent missing frames by explicit skipped records")
        
        if now <= self.last_timestamp.get(camera, float("-inf")):
            raise ValueError(f"Camera {camera}: timestamps must increase strictly")

        self.last_frame[camera] = frame_id
        self.last_timestamp[camera] = now
        events = []
        seen_track_ids = set()

        # Expire stale tracking states before processing a reappearing ID.
        for key, state in list(self.states.items()):
            if key[0] == camera and now - state.last_seen > 2 * self.confirmation_seconds:
                del self.states[key]

        for track in message["tracks"]:
            if track["class_id"] != 0:
                continue
            track_id = int(track["track_id"])
            if track_id in seen_track_ids:
                raise ValueError(f"Duplicate track ID {track_id} in camera {camera} frame {frame_id}")
            seen_track_ids.add(track_id)
            x, y = bbox_foot_point(track["bbox"])

            for zone in self.zones[camera]:
                inside = point_in_polygon(x, y, zone.polygon)
                key = (camera, zone.zone_id, track_id)
                state = self.states.setdefault(key, TrackState(last_seen=now))
                state.last_seen = now
                state.history.append((now, frame_id, inside))
                if state.confirmed is inside:
                    self._prune(state.history, now)
                    continue
                if not self._has_votes(state.history, now, inside):
                    continue
                old_state = state.confirmed
                state.confirmed = inside
                if old_state is False and inside:
                    cutoff = now - self.confirmation_seconds
                    first = next(row for row in state.history
                                 if row[0] >= cutoff and row[2] is True)
                    events.append({
                        "camera_id": camera,
                        "zone_id": zone.zone_id,
                        "track_id": track_id,
                        "method": "foot_point",
                        "entry_frame": first[1],
                        "confirmed_frame": frame_id,
                        "entry_time_s": first[0],
                        "confirmed_time_s": now,
                    })

        # For each missing track, retain an explicit unknown observation.
        for key, state in list(self.states.items()):
            if key[0] == camera and key[2] not in seen_track_ids:
                state.history.append((now, frame_id, None))
                self._prune(state.history, now)

        return events

    def confirmed_state(self, camera: str, zone_id: str, track_id: int) -> Optional[bool]:
        """Return True / False / None for a camera, zone, and tracked person."""
        state = self.states.get((camera, zone_id, int(track_id)))
        return state.confirmed if state else None
