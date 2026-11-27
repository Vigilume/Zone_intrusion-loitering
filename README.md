# Vigilume — Zone Intrusion & Loitering

Event detection modules for the Vigilume intelligent CCTV video analytics system. **Zone Intrusion is implemented; Loitering is planned.** This repository consumes tracked person observations from [Visual Perception](https://github.com/Vigilume/visual-perception) rather than running its own detection or tracking models inside the event engine.

## Architecture

```mermaid
flowchart LR
    V[CCTV frames] --> P[Visual Perception]
    P --> R[Per-frame records]
    R --> S[Prediction storage / JSONL]
    R --> A[Adapter]
    S -. Offline replay .-> A
    Z[Configured polygons] --> G[Foot-point and ray casting]
    A --> G
    G --> T[Temporal voting and state]
    T --> E[Confirmed intrusion events]
    E -. Proposed downstream integration .-> D[Storage, notifications and reporting]
```

The offline runners support video processing, JSONL replay and diagnostic video rendering. The persistent bridge also exposes a direct record-by-record interface for live integration; live end-to-end deployment has not yet been validated.

## Repository layout

```text
Zone_intrusion-loitering/
├── zone_intrusion_integration/
│   ├── __init__.py
│   ├── intrusion/
│   │   ├── __init__.py
│   │   ├── adapters.py       # Normalize perception records
│   │   ├── bridge.py         # Persistent integration interface
│   │   ├── engine.py         # Temporal state and entry events
│   │   ├── geometry.py       # Foot-point and point-in-polygon test
│   │   ├── visualize.py      # Annotated video rendering
│   │   └── zones.py          # Zone configuration and validation
│   ├── evaluation/           # Independent annotation and scoring tools
│   │   ├── __init__.py
│   │   ├── annotate_ground_truth.py
│   │   ├── benchmark_intrusion.py
│   │   ├── evaluate_intrusion.py
│   │   ├── evaluation_common.py
│   │   └── README.md
│   ├── draw_zone.py
│   ├── run_video.py          # Main offline entry point
│   ├── run_full_test.py      # Pipeline orchestration used by run_video.py
│   ├── run_intrusion.py      # Replay saved predictions
│   └── requirements-existing-venv.txt
├── zones.json
├── .gitignore
└── README.md
```

## 1. Installation (Windows / PowerShell / uv)

Requirements: Python 3.10 or newer (use the team's compatible Perception environment), [uv](https://docs.astral.sh/uv/), and GUI-enabled OpenCV for interactive drawing. CUDA is needed for the default GPU inference mode; CPU inference is also supported.

Clone this repository and run subsequent commands from its root:

```powershell
git clone https://github.com/Vigilume/Zone_intrusion-loitering.git
cd Zone_intrusion-loitering
```

Reuse your existing Python environment by activating it. If you have no suitable environment, create one with `uv venv --python 3.11` and activate it with `.\.venv\Scripts\Activate.ps1`. Then install dependencies into the active environment:

```powershell
uv pip install --python "$env:VIRTUAL_ENV\Scripts\python.exe" -r .\zone_intrusion_integration\requirements-existing-venv.txt
```

Use `opencv-python` rather than installing both GUI and headless OpenCV packages in the same environment. Keep any existing CUDA-enabled PyTorch installation compatible with the team’s Perception setup. Requirements are not fully version-pinned.

### Optional: full video inference

To generate Perception predictions from a video, clone the separate repository locally:

```powershell
git clone https://github.com/Vigilume/visual-perception.git
```

Follow its setup instructions using the same environment. Supply its model weights separately (not stored in Git):

```text
visual-perception/
├── run_pipeline.py
├── tools/validate_jsonl.py
├── configs/trackers/bytetrack_buffer_60.yaml
└── models/
    ├── detection/yolo26s.pt
    └── pose/yolo26s-pose.pt
```

Alternatively pass `--perception-dir`, `--detector-weights` and `--pose-weights` to the runner. The default person tracker in `run_full_test.py` is the 60-frame ByteTrack buffer configuration in the Perception repository. For CPU inference use `--device cpu`.

Place your own input videos under `datasets/` or provide an explicit video path. **If you already have Perception JSONL predictions, you can replay them without cloning Perception or downloading weights.**

## 2. Run the complete offline workflow

From the repository root, with your environment activated:

```powershell
uv run --no-project python .\zone_intrusion_integration\run_video.py
```

The runner lists local videos, reuses or creates a zone configuration, runs Perception when necessary, and replays the predictions through the intrusion engine. For example (supply this video locally first):

```powershell
uv run --no-project python .\zone_intrusion_integration\run_video.py `
  --video .\datasets\intel\worker-zone-detection.mp4 `
  --frame 300 `
  --confirmation-seconds 0.5 `
  --vote-threshold 0.9
```

`run_video.py` imports the orchestration function from `run_full_test.py`; retain both files. Perception subprocesses use the same Python interpreter (`sys.executable`). When running inference, the pipeline validates the generated JSONL with Perception's validator before replaying it.

### Replay existing predictions

```powershell
uv run --no-project python .\zone_intrusion_integration\run_video.py `
  --video .\datasets\intel\worker-zone-detection.mp4 `
  --predictions .\results\worker-zone-detection\perception\worker-zone-detection_predictions.jsonl `
  --output-dir .\results\worker_replay
```

For event-only replay (no video or model weights needed):

```powershell
uv run --no-project python .\zone_intrusion_integration\run_intrusion.py `
  --predictions .\results\worker-zone-detection\perception\worker-zone-detection_predictions.jsonl `
  --zones .\zones.json `
  --zone-key worker-zone-detection `
  --output-dir .\results\intrusion_replay
```

Add `--video <video-path>` to `run_intrusion.py` to render the diagnostic video as well. Use `--help` on each runner to see all supported options.

## 3. Configure zones

Zones are polygons expressed in original-frame pixel coordinates. Each configuration has a reference resolution `[width, height]` and one or more named polygons. The engine requires incoming frames to match the configured resolution. The bundled `zones.json` contains example configurations for the Intel and VIRAT clips; these polygons are specific to those recordings, not reusable for arbitrary cameras.

For an offline experiment, use the video filename stem as the top-level key. The runner maps it to the camera ID in the predictions. For live integration use actual camera IDs, as in this illustrative example:

```json
{
  "cam_01": {
    "resolution": [1920, 1080],
    "zones": [
      {"zone_id": "entrance", "polygon": [[100,100],[500,100],[500,600],[100,600]]},
      {"zone_id": "equipment", "polygon": [[600,200],[1100,200],[1100,800],[600,800]]}
    ]
  }
}
```

Draw a new zone directly (choose an unused ID to append a zone):

```powershell
uv run --no-project python .\zone_intrusion_integration\draw_zone.py `
  --video .\datasets\intel\worker-zone-detection.mp4 `
  --frame 300 `
  --camera-id worker-zone-detection `
  --zone-id restricted_03 `
  --zones .\zones.json
```

Controls: left-click adds a vertex; right-click or **U** undoes; **C** clears; **S** saves; **Esc** cancels. The interactive runner can also use `--add-zone --zone-id restricted_03` or `--redraw-zone --zone-id restricted_02`. Without these flags, existing polygons are reused. Supply `--predictions` to avoid repeating inference after changing zones.

## 4. Input and output contract

The adapter consumes Perception schema version `1.0`. Example excerpt of a processed frame (other Perception fields omitted):

```json
{
  "schema_version": "1.0",
  "status": "processed",
  "camera_id": "cam_01",
  "frame_id": 32,
  "timestamp": 1.0,
  "frame_size": [1920, 1080],
  "people": [{"class_id": 0, "track_id": 7, "xyxy": [500,400,700,650]}]
}
```

The adapter validates relevant fields, preserves camera/frame/time metadata, omits untracked people from temporal processing and converts `people[].xyxy` into `tracks[].bbox`. It also reports `untracked_people`. The adapted record is a Python dictionary; `frame_size` becomes a tuple.

```python
{
    "camera_id": "cam_01", "frame_id": 32, "timestamp": 1.0,
    "frame_size": (1920, 1080), "status": "processed",
    "tracks": [{"track_id": 7, "class_id": 0, "bbox": [500, 400, 700, 650]}],
    "untracked_people": 0
}
```

The engine returns a list of zero or more confirmed entry events for each frame. Example event (illustrative values):

```json
[
  {
    "camera_id": "cam_01",
    "zone_id": "entrance",
    "track_id": 7,
    "method": "foot_point",
    "entry_frame": 32,
    "confirmed_frame": 47,
    "entry_time_s": 1.0,
    "confirmed_time_s": 1.46875
  }
]
```

`entry_time_s` is an estimated entry time derived from the confirming observation window, not a manually measured crossing time. `confirmed_time_s` is when the engine confirms entry in video time. A common `event_type` field is a proposed addition for downstream routing; it is not assumed in the documented existing schema. Check the current source before extending the schema.

## 5. Detection method

1. Compute the bounding-box bottom-center point: `((x1 + x2) / 2, y2)`.
2. Apply ray casting to every configured zone. Odd ray intersections indicate inside, even intersections indicate outside; boundary points count as inside.
3. Maintain state per `(camera_id, zone_id, track_id)`. Confirm a candidate state using a timestamp-based observation window, sufficient history, agreement from the latest observation and the voting threshold.
4. Emit an event only on a confirmed `OUTSIDE -> INSIDE` transition. A confirmed exit rearms the track. Initial `UNKNOWN -> INSIDE` does not generate an entry event.

| Parameter | Selected default |
|---|---:|
| Confirmation window | 0.5 seconds |
| Vote threshold | 0.9 (90%) |
| Stale state expiry | 1.0 second (twice the window) |

The vote is a fraction of observations within the time window, not a probability or time-weighted occupancy measure. Missing/skipped observations do not count as confirmed exits.

## 6. Direct integration with Visual Perception

Import from the repository root and keep **one persistent bridge instance** across frames. Use a zone configuration keyed by real camera IDs.

```python
from zone_intrusion_integration.intrusion import (
    load_zones, PerceptionIntrusionBridge,
)

zones = load_zones("camera_zones.json")  # Supply your own camera-keyed config
bridge = PerceptionIntrusionBridge(
    zones, confirmation_seconds=0.5, vote_threshold=0.9
)

# Integration callback: call once for each incoming Perception record.
def on_perception_record(record):
    events = bridge.process_record(record)
    return events  # Forward to the downstream event consumer
```

The callback illustrates the interface, not a deployed message transport or notification service. Frame IDs must be consecutive and timestamps strictly increasing per camera. Deliver empty and explicit skipped records as well as positive detections. Interleaved camera streams are supported by state keys, but concurrent calls and large-scale throughput have not been validated. Track IDs are local to each camera; cross-camera identity matching is not implemented.

## 7. Local outputs

The default offline workflow writes:

```text
results/<video-stem>/
├── perception/<video-stem>_predictions.jsonl
└── intrusion/
    ├── intrusion_events.csv
    ├── intrusion_events.jsonl
    ├── run_summary.json
    └── intrusion_annotated.mp4
```

When reusing existing predictions, no new Perception output is required. Use `--skip-render` with the video runner to skip the annotated MP4. Generated outputs, local videos, model weights, tracking CSVs and virtual environments are not committed.

## 8. Evaluation

See the [evaluation README](zone_intrusion_integration/evaluation/README.md) for manual ground truth, event-level matching, accuracy metrics, timing benchmarks and sensitivity experiments. The evaluation tools are separate from the detection engine.

## 9. Limitations and future work

- The bounding-box foot-point approximates floor contact; occlusion and inaccurate boxes can affect classification.
- Fixed polygons assume a stationary camera; camera movement can misalign physical boundaries.
- Track ID changes, missing observations and initial inside occupancy can prevent alerts.
- Brief intrusions may not obtain sufficient temporal evidence.
- Offline replay timing does not measure total live system latency. Independent test footage and multi-camera stress testing are still needed.

Spatial-method reference: Ni et al., *Detection of Underground Dangerous Area Based on Improving YOLOV8*, Electronics 13(3), 623 (2024), [DOI](https://doi.org/10.3390/electronics13030623).
