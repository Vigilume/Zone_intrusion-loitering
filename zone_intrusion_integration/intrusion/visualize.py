"""Render one annotated foot-point video for all zones of a camera."""

from pathlib import Path

import cv2
import numpy as np

from .adapters import iter_perception_jsonl
from .engine import IntrusionEventEngine
from .geometry import bbox_foot_point, point_in_polygon
from .zones import Zone, _check_zones

ZONE_COLORS = [(255, 160, 60), (160, 80, 255), (80, 210, 210),
               (255, 140, 180), (130, 220, 100), (160, 170, 245)]  # BGR


def render_intrusion(video_path, predictions_path, output_path,
                     zones: list[Zone], camera_id: str,
                     confirmation_seconds=0.5, vote_threshold=0.9,
                     panel_width=640):
    """Replay one source video and one Perception JSONL, drawing all its zones.

    This visualizer accepts a single-camera source video starting at frame 0.
    For interleaved multi-camera production streams, use the bridge directly.
    """
    _check_zones(camera_id, zones)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        cap.release()
        raise ValueError("Unable to determine output-video playback FPS")
    width, height = zones[0].resolution
    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if actual != (width, height):
        cap.release()
        raise ValueError(f"Source video dimensions {actual} != configured zones {(width, height)}")

    panel_height = max(1, round(panel_width * height / width))
    sx, sy = panel_width / width, panel_height / height
    polygons = [np.array([(round(x * sx), round(y * sy)) for x, y in zone.polygon],
                         dtype=np.int32) for zone in zones]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (panel_width, panel_height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"VideoWriter failed for {output_path}")

    engine = IntrusionEventEngine({camera_id: zones}, confirmation_seconds, vote_threshold)
    rendered = 0
    next_video_frame = 0
    try:
        for message in iter_perception_jsonl(predictions_path):
            if message["camera_id"] != camera_id:
                raise ValueError("Unexpected camera in single-video visualization")
            while next_video_frame < message["frame_id"]:
                if not cap.grab():
                    raise ValueError("Source video ended before requested frame")
                next_video_frame += 1
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Source video ended at frame {next_video_frame}")
            next_video_frame += 1
            new_events = engine.process_frame(message)
            view = cv2.resize(frame, (panel_width, panel_height))

            # Show all restricted zones with distinct outlines and faint fills.
            for idx, (zone, polygon) in enumerate(zip(zones, polygons)):
                color = ZONE_COLORS[idx % len(ZONE_COLORS)]
                tinted = view.copy()
                cv2.fillPoly(tinted, [polygon], color)
                view = cv2.addWeighted(tinted, 0.12, view, 0.88, 0)
                cv2.polylines(view, [polygon], True, color, 2)
                x, y = polygon[0]
                cv2.putText(view, zone.zone_id, (max(2, int(x)), max(48, int(y) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

            for track in message["tracks"]:
                tid = track["track_id"]
                bbox = track["bbox"]
                fx, fy = bbox_foot_point(bbox)
                inside_ids = [z.zone_id for z in zones if point_in_polygon(fx, fy, z.polygon)]
                color = (0, 0, 255) if inside_ids else (0, 220, 0)
                x1, y1, x2, y2 = bbox
                p1 = (round(x1 * sx), round(y1 * sy))
                p2 = (round(x2 * sx), round(y2 * sy))
                cv2.rectangle(view, p1, p2, color, 2)
                cv2.circle(view, (round(fx * sx), round(fy * sy)), 5, color, -1)
                confirmed = [z.zone_id for z in zones
                             if engine.confirmed_state(camera_id, z.zone_id, tid) is True]
                status_text = "CONF:" + (",".join(confirmed) if confirmed else "none")
                cv2.putText(view, f"ID {tid} {status_text}"[:52],
                            (max(0, p1[0]), max(47, p1[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            cv2.rectangle(view, (0, 0), (panel_width, 35), (20, 20, 20), -1)
            cv2.putText(view, f"FOOT POINT | {camera_id} | frame {message['frame_id']}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
            if new_events:
                zone_text = ", ".join(sorted({ev["zone_id"] for ev in new_events}))
                cv2.putText(view, f"INTRUSION: {zone_text}"[:55],
                            (10, max(55, panel_height - 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 255), 2)
            writer.write(view)
            rendered += 1
    finally:
        cap.release()
        writer.release()
    return rendered
