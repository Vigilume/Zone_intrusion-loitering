"""Replay a real Perception JSONL file through foot-point intrusion detection."""

import argparse
import csv
import itertools
import json
from pathlib import Path

from intrusion.adapters import iter_perception_jsonl
from intrusion.engine import IntrusionEventEngine
from intrusion.zones import load_zones

EVENT_FIELDS = ["camera_id", "zone_id", "track_id", "method", "entry_frame",
                "confirmed_frame", "entry_time_s", "confirmed_time_s"]


def run(predictions, zones_file, output_dir, *, zone_key=None,
        confirmation_seconds=0.5, vote_threshold=0.9,
        video=None, panel_width=640):
    records = iter(iter_perception_jsonl(predictions))
    first = next(records, None)
    if first is None:
        raise ValueError("Empty Perception JSONL")
    camera_id = first["camera_id"]
    all_zones = load_zones(zones_file, zone_key=zone_key)
    key = zone_key or camera_id
    if key not in all_zones:
        raise ValueError(f"No zones for {key!r}. Supply --zone-key for video-named zones")
    zones = all_zones[key]
    engine = IntrusionEventEngine({camera_id: zones}, confirmation_seconds, vote_threshold)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "intrusion_events.csv"
    jsonl_path = output_dir / "intrusion_events.jsonl"
    counts = {"processed_frames": 0, "skipped_frames": 0,
              "untracked_people_skipped": 0,
              "total_events": 0,
              "events_by_zone": {z.zone_id: 0 for z in zones}}
    first_epoch = first["timestamp"]

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file, \
         jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        writer = csv.DictWriter(csv_file, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        for message in itertools.chain([first], records):
            if message["camera_id"] != camera_id:
                raise ValueError("One input JSONL file must contain a single camera_id")
            events = engine.process_frame(message)
            counts["processed_frames" if message["status"] == "processed"
                   else "skipped_frames"] += 1
            counts["untracked_people_skipped"] += message["untracked_people"]
            for event in events:
                writer.writerow(event)
                jsonl_file.write(json.dumps(event, allow_nan=False) + "\n")
                counts["events_by_zone"][event["zone_id"]] += 1
                counts["total_events"] += 1

    counts.update({"camera_id": camera_id,
                   "zone_ids": [z.zone_id for z in zones],
                   "start_timestamp": first_epoch,
                   "confirmation_seconds": confirmation_seconds,
                   "vote_threshold": vote_threshold,
                   "method": "foot_point",
                   "source_jsonl": str(predictions),
                   "events_csv": str(csv_path),
                   "events_jsonl": str(jsonl_path)})
    if video is not None:
        from intrusion.visualize import render_intrusion
        output_video = output_dir / "intrusion_annotated.mp4"
        counts["rendered_frames"] = render_intrusion(
            video, predictions, output_video, zones, camera_id,
            confirmation_seconds, vote_threshold, panel_width)
        counts["video_output"] = str(output_video)
    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Replay Perception JSONL with foot-point zone intrusion")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--zones", type=Path, required=True)
    parser.add_argument("--zone-key", help="Zone file key (video stem), if different from camera_id")
    parser.add_argument("--output-dir", type=Path, default=Path("results/intrusion"))
    parser.add_argument("--confirmation-seconds", type=float, default=0.5)
    parser.add_argument("--vote-threshold", type=float, default=0.9)
    parser.add_argument("--video", type=Path, help="Optional source video for annotated MP4")
    parser.add_argument("--panel-width", type=int, default=640)
    args = parser.parse_args()
    if args.panel_width < 160:
        parser.error("--panel-width must be >= 160")
    result = run(args.predictions, args.zones, args.output_dir,
                 zone_key=args.zone_key,
                 confirmation_seconds=args.confirmation_seconds,
                 vote_threshold=args.vote_threshold,
                 video=args.video, panel_width=args.panel_width)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
