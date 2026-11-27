"""Run Vigilume Perception and Zone Intrusion with the SAME Python environment.

This script is run from the user's existing notebook venv; subprocess calls use
sys.executable, never a new venv. The source video is processed by Perception
once, then its JSONL is replayed through our standalone event engine.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from intrusion.zones import load_zones
from run_intrusion import run as run_intrusion


def execute(video: Path, zones: Path, output_dir: Path, *,
            perception_dir: Path | None = None,
            predictions: Path | None = None,
            camera_id: str = "cam_01", zone_key: str | None = None,
            detector_weights: Path | None = None,
            pose_weights: Path | None = None,
            person_tracker: str | None = "configs/trackers/bytetrack_buffer_60.yaml",
            capture_start_epoch: float = 0.0,
            source_fps: float | None = None,
            device: str = "0", imgsz: int = 640, batch_size: int = 4,
            max_frames: int | None = None,
            confirmation_seconds: float = 0.5, vote_threshold: float = 0.9,
            render: bool = True,
            panel_width: int = 640) -> dict:
    video = Path(video).expanduser().resolve()
    zones = Path(zones).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if not zones.is_file():
        raise FileNotFoundError(f"Zone file not found: {zones}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1")
    if source_fps is not None and source_fps <= 0:
        raise ValueError("source_fps must be > 0")
    if capture_start_epoch < 0:
        raise ValueError("capture_start_epoch cannot be negative")

    # Notebook config normally keys zones by filename, while direct integration
    # keys zones by camera ID. Support either convention transparently.
    keys = json.loads(zones.read_text(encoding="utf-8"))
    resolved_key = zone_key or (video.stem if video.stem in keys else camera_id)
    load_zones(zones, zone_key=resolved_key)  # Validate the selected zones.

    output_dir.mkdir(parents=True, exist_ok=True)
    if predictions is None:
        if perception_dir is None:
            raise ValueError("Pass --perception-dir to run detection, or --predictions to replay its output")
        perception_dir = Path(perception_dir).expanduser().resolve()
        pipeline = perception_dir / "run_pipeline.py"
        validator = perception_dir / "tools" / "validate_jsonl.py"
        if not pipeline.is_file() or not validator.is_file():
            raise FileNotFoundError("--perception-dir must point to the visual-perception repository root")
        detector = Path(detector_weights).expanduser().resolve() if detector_weights else perception_dir / "models/detection/yolo26s.pt"
        pose = Path(pose_weights).expanduser().resolve() if pose_weights else perception_dir / "models/pose/yolo26s-pose.pt"
        for label, path in [("Detector weights", detector), ("Pose weights", pose)]:
            if not path.is_file():
                raise FileNotFoundError(
                    f"{label} missing: {path}\n"
                    "The GitHub repository does not include .pt weights. "
                    "Place them in models/ or specify --detector-weights / --pose-weights."
                )
        pred_output_dir = output_dir / "perception"
        pred_output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(pipeline), str(video),
            "--camera-id", camera_id,
            "--capture-start-epoch", str(capture_start_epoch),
            "--detector-weights", str(detector),
            "--pose-weights", str(pose),
            "--output", str(pred_output_dir),
            "--device", device,
            "--imgsz", str(imgsz),
            "--batch-size", str(batch_size),
        ]
        if person_tracker is not None:
            tracker_path = Path(person_tracker)
            if tracker_path.is_file():
                person_tracker = str(tracker_path.resolve())
            elif (perception_dir / person_tracker).is_file():
                person_tracker = str((perception_dir / person_tracker).resolve())
            command += ["--person-tracker", person_tracker]
        if max_frames is not None:
            command += ["--max-frames", str(max_frames)]
        if source_fps is not None:
            command += ["--source-fps", str(source_fps)]

        print(f"Python interpreter: {sys.executable}", flush=True)
        print("Stage 1/3 — Running Perception (YOLO Pose + ByteTrack)...", flush=True)
        subprocess.run(command, cwd=str(perception_dir), check=True)
        predictions = pred_output_dir / f"{video.stem}_predictions.jsonl"
        if not predictions.is_file():
            raise FileNotFoundError(f"Perception output not created: {predictions}")
        print("Stage 2/3 — Validating Perception JSONL...", flush=True)
        subprocess.run([sys.executable, str(validator), str(predictions)],
                       cwd=str(perception_dir), check=True)
    else:
        predictions = Path(predictions).expanduser().resolve()
        if not predictions.is_file():
            raise FileNotFoundError(f"Perception JSONL not found: {predictions}")
        print("Using existing Perception JSONL (skipping model inference).", flush=True)

    print("Stage 3/3 — Running intrusion event engine...", flush=True)
    summary = run_intrusion(
        predictions=predictions, zones_file=zones,
        output_dir=output_dir / "intrusion", zone_key=resolved_key,
        confirmation_seconds=confirmation_seconds,
        vote_threshold=vote_threshold,
        video=video if render else None,
        panel_width=panel_width,
    )
    summary["python_executable"] = sys.executable
    summary["video_path"] = str(video)
    summary["zone_key"] = resolved_key
    summary["predictions_path"] = str(predictions)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Test a video through Perception + Zone Intrusion using the current Python venv"
    )
    parser.add_argument("--video", required=True, type=Path,
                        help="Source video from your notebook datasets directory")
    parser.add_argument("--zones", type=Path, default=Path("zones.json"),
                        help="Existing notebook zones.json")
    parser.add_argument("--zone-key", help="Override zone config key; defaults to video stem if available")
    parser.add_argument("--perception-dir", type=Path,
                        help="Root of locally cloned Vigilume/visual-perception repository")
    parser.add_argument("--predictions", type=Path,
                        help="Existing Perception JSONL; skips running YOLO/ByteTrack")
    parser.add_argument("--output-dir", type=Path, default=Path("results/full_test"))
    parser.add_argument("--camera-id", default="cam_01")
    parser.add_argument("--detector-weights", type=Path,
                        help="Override detector .pt or TensorRT .engine weights")
    parser.add_argument("--pose-weights", type=Path,
                        help="Override pose .pt or TensorRT .engine weights")
    parser.add_argument("--person-tracker", default="configs/trackers/bytetrack_buffer_60.yaml",
                        help="Person tracker config relative to Perception root or absolute")
    parser.add_argument("--capture-start-epoch", type=float, default=0.0,
                        help="Capture start Unix epoch; 0 for relative timing in test clips")
    parser.add_argument("--source-fps", type=float,
                        help="Override incorrect source FPS metadata")
    parser.add_argument("--device", default="0", help="CUDA GPU 0 or cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-frames", type=int, help="First N frames only for a quick run")
    parser.add_argument("--confirmation-seconds", type=float, default=0.5)
    parser.add_argument("--vote-threshold", type=float, default=0.9)
    parser.add_argument("--skip-render", action="store_true", help="Skip diagnostic MP4")
    parser.add_argument("--panel-width", type=int, default=640)
    args = parser.parse_args()
    execute(video=args.video, zones=args.zones, output_dir=args.output_dir,
            perception_dir=args.perception_dir, predictions=args.predictions,
            camera_id=args.camera_id, zone_key=args.zone_key,
            detector_weights=args.detector_weights, pose_weights=args.pose_weights,
            person_tracker=args.person_tracker,
            capture_start_epoch=args.capture_start_epoch,
            source_fps=args.source_fps, device=args.device,
            imgsz=args.imgsz, batch_size=args.batch_size,
            max_frames=args.max_frames,
            confirmation_seconds=args.confirmation_seconds,
            vote_threshold=args.vote_threshold,
            render=not args.skip_render, panel_width=args.panel_width)


if __name__ == "__main__":
    main()
