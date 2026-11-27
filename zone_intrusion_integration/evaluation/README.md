# Zone Intrusion — Evaluation

This directory contains offline annotation, accuracy evaluation and performance benchmarking tools for the existing bounding-box foot-point engine. See the [repository README](../../README.md) for installation, input contracts and execution instructions.

## 1. Evaluation setup

Use the same original video, fixed zone polygons and complete Perception JSONL for all configurations being compared. No YOLO inference is needed for evaluation. The selected baseline is **0.5 seconds / 90% voting**.

Run all commands from the repository root with the existing `uv` environment activated. Evaluation scripts are now package modules and must be launched with `python -m`, not by executing the individual `.py` files directly.

| File | Role |
|---|---|
| `annotate_ground_truth.py` | Independent manual entry/exit annotation and track association |
| `evaluate_intrusion.py` | Event matching, accuracy and delay evaluation |
| `benchmark_intrusion.py` | Module-only processing latency benchmark |
| `evaluation_common.py` | Shared input and annotation helpers |

Supply your own local input files. The Intel commands below assume `datasets/intel/worker-zone-detection.mp4` and its corresponding JSONL in `results/worker-zone-detection/perception/`. Do not commit predictions, ground truth, videos or generated evaluation outputs.

## 2. Create independent ground truth

```powershell
uv run --no-project python -m zone_intrusion_integration.evaluation.annotate_ground_truth `
  --video .\datasets\intel\worker-zone-detection.mp4 `
  --predictions .\results\worker-zone-detection\perception\worker-zone-detection_predictions.jsonl `
  --zones .\zones.json `
  --zone-key worker-zone-detection `
  --output .\ground_truth\worker-zone-detection.json
```

### Annotation policy

- Follow the configured image-space polygon, even if camera shake moves the physical restricted area. Estimate the person's central ground position manually, independently of the algorithm's bounding-box foot-point. Boundary points count as inside.
- Label every observable outside-to-inside crossing in every zone, including brief entries. Initial occupancy and people first seen inside without an observable crossing are not verified entry events.
- Mark the first inside frame and the first subsequent outside frame (exclusive exit). Do not treat temporary occlusion as exit. If still inside at clip end, the tool closes the interval at end-of-video.
- For overlapping zones, label each entry independently. Reuse a manual person ID for the same physical person across zones or reentries.
- Do not inspect predicted intrusion alerts while labeling. Use neutral track overlays only to associate identity after judging crossings. Document unobservable crossings or ambiguous ground surfaces.

### Controls

Focus the video window before using shortcuts. For text prompts, switch to PowerShell, enter your response, and return focus to the video window.

| Key | Action |
|---|---|
| Space | Play / pause |
| A / D | Previous / next frame |
| J / L | Back / forward ten frames |
| G | Jump to a frame |
| Z | Cycle zones (yellow indicates selected zone) |
| E | Mark entry; enter manual person ID, e.g. `P1` |
| X | Mark exclusive exit for the same person in the selected zone |
| V | List annotations and mappings |
| T | Toggle neutral boxes and track IDs |
| M | Map event ID, e.g. `GT001`, to observed numeric track IDs |
| R | Remove incorrect event by event ID |
| S | Save draft |
| Q / Esc | Quit and save |
| F | Finalize at the last frame after reviewing all zones and identities |

For `M`, enter one track ID or comma-separated IDs if tracking changed (`7,12`, for example). Enter `NONE` only if the person genuinely has no associated track. Unresolved mappings prevent finalization. Reopening finalized ground truth marks it as a draft until finalized again.

The tool records a frozen polygon snapshot and SHA-256 fingerprints of the video and predictions. It checks the JSONL coverage of the decoded video. These checks help catch accidental changes, but they do not prove that the manual annotations or ID associations are correct.

## 3. Event-level accuracy evaluation

After finalizing ground truth, run:

```powershell
uv run --no-project python -m zone_intrusion_integration.evaluation.evaluate_intrusion `
  --predictions .\results\worker-zone-detection\perception\worker-zone-detection_predictions.jsonl `
  --zones .\zones.json `
  --zone-key worker-zone-detection `
  --ground-truth .\ground_truth\worker-zone-detection.json `
  --output-dir .\results\worker_accuracy_05s_90 `
  --confirmation-seconds 0.5 `
  --vote-threshold 0.9 `
  --early-tolerance 0.1 `
  --late-tolerance 1.5 `
  --exit-grace 0.25 `
  --repeats 5
```

The evaluator matches alerts one-to-one to ground-truth events (maximum number of eligible matches), requiring the same zone and an associated track ID. The alert confirmation timestamp must satisfy:

```text
manual_entry - early_tolerance
    <= confirmed_time
    <= min(manual_entry + late_tolerance, manual_exit + exit_grace)
```

| Matching parameter | Default |
|---|---:|
| Early tolerance | 0.1 s |
| Late tolerance | 1.5 s |
| Exit grace | 0.25 s |

Freeze these tolerances when comparing configurations. A late alert may count as an unmatched prediction and a missed ground-truth event; this does not necessarily mean the engine never detected the person. Report any alternative matching policy separately.

- **TP:** matched alert; **FP:** unmatched alert (including duplicates); **FN:** unmatched manual entry.
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 × TP / (2 × TP + FP + FN).

Undefined metrics are stored as null/blank: precision when no alerts exist, recall when no true entries exist, and F1 when TP, FP and FN are all zero. Metrics use fractions between 0 and 1.

### Generated outputs

| File | Contents |
|---|---|
| `evaluation_summary.json` | Aggregate and per-zone metrics, parameters and timing statistics |
| `metrics.csv` | Tabular metrics |
| `bbox_events.csv` | Engine-generated events |
| `bbox_matches.csv` | Event-level TP/FP/FN and identity/timing association |

Inspect the unmatched events with PowerShell:

```powershell
Import-Csv .\results\worker_accuracy_05s_90\bbox_matches.csv |
  Where-Object { $_.result -ne "TP" } |
  Format-Table -AutoSize
```

## 4. Processing latency benchmark

Ground truth is not required for the standalone latency benchmark:

```powershell
uv run --no-project python -m zone_intrusion_integration.evaluation.benchmark_intrusion `
  --predictions .\results\worker-zone-detection\perception\worker-zone-detection_predictions.jsonl `
  --zones .\zones.json `
  --zone-key worker-zone-detection `
  --confirmation-seconds 0.5 `
  --vote-threshold 0.9 `
  --repeats 5 `
  --output .\results\worker_latency.json
```

The evaluation and benchmark use a warm-up replay and repeated measured replays with fresh engine state. Five repetitions measure timing variability, not five independent accuracy tests.

Distinguish these quantities:

| Measure | Meaning |
|---|---|
| Processing latency | Wall-clock time for adapter + event engine per record; excludes disk reading, video decoding, inference, tracking, rendering and alert delivery |
| Manual entry-to-confirmation delay | Video-time difference between the manual crossing and matched confirmation; only matched events are included |
| Estimated confirmation delay | Video-time difference between the engine's estimated entry and its confirmation; available without manual ground truth, not actual crossing delay |

Timing values in the outputs are milliseconds; multiply by 1,000 to express them in microseconds. Report mean and percentiles, not only maximum or theoretical throughput. The mean delay may differ across configurations because the matched events differ. Compare common matched events for a paired delay analysis.

## 5. Sensitivity experiments

Use the same predictions, annotations, zones and matching tolerances. Change `--confirmation-seconds` and/or `--vote-threshold` and choose a separate `--output-dir` for each experiment.

| Configuration | Window | Vote threshold |
|---|---:|---:|
| Original | 1.0 s | 0.9 |
| Selected baseline | 0.5 s | 0.9 |
| Experimental alternative | 0.5 s | 0.8 |

The 90% setting remains the project default. Do not interpret its stronger agreement requirement as proven superiority on unseen footage. The evaluator's `short_entries` category is relative to the confirmation window, so use fixed duration bins for fair comparisons across windows.

## 6. Independent evaluation and limitations

For VIRAT, use `VIRAT_S_000101` as the zone key, corresponding prediction and annotation filenames, and `datasets/VIRAT_S_000101.mp4` as the video path. Generate or obtain the appropriate predictions first.

Use held-out videos that did not influence parameter selection. Freeze the baseline, annotation policy and matching settings before scoring. For multiple videos, aggregate TP, FP and FN to compute micro-averaged metrics; report sample sizes and scene conditions. If testing informs further tuning, use a new held-out test set for the final claim.

This is **event-level evaluation**, not frame-level spatial classification accuracy. Tracking ID association depends on the shared tracker output. A single clip does not establish deployment-wide reliability, and module-only latency is not end-to-end system latency. Fixed image-space polygons also do not test physical boundary tracking under camera movement.

All generated ground truth and results are local artifacts and are excluded from the repository.
