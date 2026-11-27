"""Interactive video -> zone -> Vigilume Perception JSONL -> intrusion workflow.

Run with the SAME Python interpreter / .venv as your old notebook.
No test suite, no YOLO inference inside the intrusion engine.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from intrusion.zones import load_zones
from run_full_test import execute

ROOT = Path(__file__).resolve().parent.parent  # notebook project root
HERE = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".mp4", ".mpg", ".mpeg", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def pick_video(datasets_dir: Path) -> Path:
    """List the user's videos when --video is omitted."""
    videos = sorted(
        p for p in datasets_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ) if datasets_dir.is_dir() else []
    if not videos:
        raise FileNotFoundError(
            f"No videos found in {datasets_dir}. Supply --video with the video's path."
        )
    print("\nAvailable videos:")
    for index, path in enumerate(videos, 1):
        print(f"  {index:2d}. {path.relative_to(datasets_dir)}")
    while True:
        answer = input(f"Choose a video [1-{len(videos)}]: ").strip()
        try:
            selection = int(answer)
            if 1 <= selection <= len(videos):
                return videos[selection - 1]
        except ValueError:
            pass
        print("Please enter a valid number.")


def ensure_zone(video: Path, zones_file: Path, frame_number: int,
                redraw: bool, add_zone: bool = False,
                zone_id: str | None = None) -> None:
    """Reuse zones, draw another zone, or replace one named polygon."""
    if frame_number < 0:
        raise ValueError("--frame must be >= 0")
    existing = load_zones(zones_file) if zones_file.is_file() else {}
    zones = existing.get(video.stem, [])
    ids = [z.zone_id for z in zones]

    if not redraw and not add_zone and zones:
        print(f"\nReusing {len(zones)} saved zones for {video.stem}: {', '.join(ids)}")
        print("Use --add-zone to draw another, or --redraw-zone to replace one.")
        return

    if add_zone:
        if zone_id is None:
            i = 1
            while f"restricted_{i:02d}" in ids:
                i += 1
            zone_id = f"restricted_{i:02d}"
        if zone_id in ids:
            raise ValueError(f"Zone {zone_id!r} exists. Use --redraw-zone to replace it.")
    elif redraw:
        zone_id = zone_id or (ids[0] if ids else "restricted_01")
        if zones and zone_id not in ids:
            raise ValueError(f"Zone {zone_id!r} does not exist. Use --add-zone.")
    else:
        zone_id = zone_id or "restricted_01"

    print(f"\nDrawing zone {zone_id!r} on frame {frame_number}...")
    print("LEFT click vertices; RIGHT click/U to undo; C to clear; S to save; ESC to cancel.")
    command = [
        sys.executable, str(HERE / "draw_zone.py"),
        "--video", str(video), "--frame", str(frame_number),
        "--camera-id", video.stem, "--zone-id", zone_id,
        "--zones", str(zones_file),
    ]
    subprocess.run(command, check=True)
    saved = load_zones(zones_file, zone_key=video.stem)[video.stem]
    if zone_id not in {z.zone_id for z in saved}:
        raise RuntimeError("Zone not saved")
    print(f"Saved zones for {video.stem}: {', '.join(z.zone_id for z in saved)}")


def show_jsonl_sample(predictions_path: Path) -> None:
    """Show a real processed JSONL record, preferring one with a tracked person."""
    first_record = None
    chosen = None
    with predictions_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if first_record is None:
                first_record = record
            if record.get("status") != "processed":
                continue
            if any(person.get("track_id") is not None for person in record.get("people", [])):
                chosen = record
                break
    record = chosen or first_record
    if record is None:
        raise ValueError(f"No JSON records found in {predictions_path}")
    tracked_person = next((p for p in record.get("people", [])
                           if p.get("track_id") is not None), None)
    print("\nPerception JSONL: sample frame", "with a tracked person" if chosen else "(no tracked person found)")
    print(json.dumps({
        "status": record.get("status"),
        "camera_id": record.get("camera_id"),
        "frame_id": record.get("frame_id"),
        "timestamp": record.get("timestamp"),
        "frame_size": record.get("frame_size"),
        "people_in_this_frame": len(record.get("people", [])),
        "sample_tracked_person": tracked_person,
    }, indent=2))


def show_events_summary(summary: dict) -> None:
    print("\n==== Zone Intrusion Results ====")
    print("Processed frames:", summary["processed_frames"])
    print("Skipped frames:", summary["skipped_frames"])
    for zone_id, count in summary["events_by_zone"].items():
        print(f"{zone_id}: {count} foot-point entry events")
    print("\nEvent CSV:", summary["events_csv"])
    print("Event JSONL:", summary["events_jsonl"])
    if "video_output" in summary:
        print("Annotated video:", summary["video_output"])
    with open(summary["events_csv"], encoding="utf-8", newline="") as handle:
        first_events = list(row for _, row in zip(range(10), csv.DictReader(handle)))
    if first_events:
        print("\nFirst confirmed entries (up to 10):")
        for e in first_events:
            print("  zone", e["zone_id"], "track", e["track_id"],
                  "frame", e["confirmed_frame"], "timestamp", e["confirmed_time_s"])
    else:
        print("\nNo confirmed entries in the selected video/zone with these settings.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Choose video, draw zone, run Perception models, inspect JSONL, test intrusion"
    )
    parser.add_argument("--video", type=Path,
                        help="Video path; omit to pick from datasets/ interactively")
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets",
                        help="Directory used by interactive video selection")
    parser.add_argument("--frame", type=int,
                        help="Frame shown for zone drawing (default 0, or prompted during video selection)")
    parser.add_argument("--redraw-zone", action="store_true",
                        help="Replace a named zone, preserving other zones")
    parser.add_argument("--add-zone", action="store_true",
                        help="Draw an additional zone for the same video/camera")
    parser.add_argument("--zone-id", help="Name of zone to add or redraw")
    parser.add_argument("--zones", type=Path, default=ROOT / "zones.json",
                        help="Existing notebook zones.json (zones keyed by video name)")
    parser.add_argument("--perception-dir", type=Path, default=ROOT / "visual-perception",
                        help="Path to your teammates' cloned perception repo")
    parser.add_argument("--predictions", type=Path,
                        help="Use an existing _predictions.jsonl instead of running models again")
    parser.add_argument("--camera-id", default="cam_01")
    parser.add_argument("--output-dir", type=Path,
                        help="Results folder (default results/<video-name>)")
    parser.add_argument("--detector-weights", type=Path,
                        help="Override location of yolo26s.pt (or exported .engine)")
    parser.add_argument("--pose-weights", type=Path,
                        help="Override location of yolo26s-pose.pt (or exported .engine)")
    parser.add_argument("--source-fps", type=float,
                        help="Override incorrect source FPS metadata; useful for some CAVIAR clips")
    parser.add_argument("--capture-start-epoch", type=float, default=0.0,
                        help="Use 0 for test videos; set real Unix epoch for recorded camera footage")
    parser.add_argument("--device", default="0", help="CUDA GPU 0 or cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-frames", type=int,
                        help="Process just the first N frames for a quick test")
    parser.add_argument("--confirmation-seconds", type=float, default=0.5)
    parser.add_argument("--vote-threshold", type=float, default=0.9)
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--panel-width", type=int, default=640)
    args = parser.parse_args()

    video = args.video.expanduser().resolve() if args.video else pick_video(args.datasets.resolve())
    if not video.is_file():
        parser.error(f"Video does not exist: {video}")
    if args.frame is None and args.video is None:
        answer = input("Frame number to draw the restricted zone [0]: ").strip()
        try:
            frame_number = int(answer) if answer else 0
        except ValueError as exc:
            parser.error("Frame number must be a nonnegative integer")
    else:
        frame_number = args.frame if args.frame is not None else 0

    zones_file = args.zones.expanduser().resolve()
    out = (args.output_dir or (ROOT / "results" / video.stem)).expanduser().resolve()

    print("\nVideo:", video)
    print("Python environment:", sys.executable)
    if args.add_zone and args.redraw_zone:
        parser.error("Choose --add-zone or --redraw-zone, not both")
    ensure_zone(video, zones_file, frame_number, args.redraw_zone,
                add_zone=args.add_zone, zone_id=args.zone_id)
    print("\nRunning Perception + Intrusion...")
    summary = execute(
        video=video, zones=zones_file, output_dir=out,
        perception_dir=args.perception_dir, predictions=args.predictions,
        camera_id=args.camera_id, zone_key=video.stem,
        detector_weights=args.detector_weights, pose_weights=args.pose_weights,
        capture_start_epoch=args.capture_start_epoch,
        source_fps=args.source_fps,
        device=args.device, imgsz=args.imgsz, batch_size=args.batch_size,
        max_frames=args.max_frames,
        confirmation_seconds=args.confirmation_seconds,
        vote_threshold=args.vote_threshold,
        render=not args.skip_render, panel_width=args.panel_width,
    )
    show_jsonl_sample(Path(summary["predictions_path"]))
    show_events_summary(summary)


if __name__ == "__main__":
    main()
