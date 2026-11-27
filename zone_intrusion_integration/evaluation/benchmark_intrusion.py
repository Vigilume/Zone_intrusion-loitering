"""Measure intrusion processing time on saved Perception JSONL, without inference or video rendering."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from ..intrusion import PerceptionIntrusionBridge, load_zones

def percentile(values, p):
    ordered = sorted(values)
    i = (len(ordered) - 1) * p / 100
    lo = int(i)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)


def stats(values):
    if not values:
        return None
    return {"samples": len(values), "mean_ms": mean(values),
            "median_ms": median(values), "p95_ms": percentile(values, 95),
            "p99_ms": percentile(values, 99), "max_ms": max(values)}


def benchmark(args):
    # Parse JSON before timing: production receives Python frame records.
    with args.predictions.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    if not records:
        raise ValueError("Empty predictions file")
    camera = records[0]["camera_id"]
    if any(r["camera_id"] != camera for r in records):
        raise ValueError("This benchmark expects one camera's JSONL file")
    key = args.zone_key or camera
    zones = load_zones(args.zones, zone_key=key)[key]
    active = [r["status"] == "processed" and any(p["track_id"] is not None
              for p in r["people"]) for r in records]

    def replay(measure):
        # Reset temporal state for every replay; don't time initialization.
        bridge = PerceptionIntrusionBridge({camera: zones},
                  confirmation_seconds=args.confirmation_seconds,
                  vote_threshold=args.vote_threshold)
        times, events = [], []
        for record in records:
            if measure:
                t0 = perf_counter_ns()
                new_events = bridge.process_record(record)
                elapsed_ms = (perf_counter_ns() - t0) / 1_000_000
                times.append(elapsed_ms)
            else:
                new_events = bridge.process_record(record)
            events.extend(new_events)
        return times, events

    replay(False)  # untimed warm-up
    all_times, active_times, other_times, run_means = [], [], [], []
    baseline_events = None
    for _ in range(args.repeats):
        times, events = replay(True)
        if baseline_events is None:
            baseline_events = events
        elif events != baseline_events:
            raise RuntimeError("Events changed between identical replays")
        all_times.extend(times)
        active_times.extend(t for t, a in zip(times, active) if a)
        other_times.extend(t for t, a in zip(times, active) if not a)
        run_means.append(mean(times))

    delays = [1000 * (e["confirmed_time_s"] - e["entry_time_s"])
              for e in baseline_events]
    summary = {
        "camera_id": camera, "zone_ids": [z.zone_id for z in zones],
        "frames_per_run": len(records), "frames_with_tracked_people": sum(active),
        "repeats": args.repeats, "confirmation_seconds": args.confirmation_seconds,
        "vote_threshold": args.vote_threshold,
        "processing_latency_all_frames": stats(all_times),
        "processing_latency_with_tracked_people": stats(active_times),
        "processing_latency_no_tracked_people": stats(other_times),
        "mean_latency_per_run_ms": run_means,
        "module_only_frames_per_second": 1000 / mean(all_times),
        "confirmed_events_per_run": len(baseline_events),
        "estimated_confirmation_delay": stats(delays),
        "confirmation_delay_note": "First positive observation in confirming window to confirmation, not ground-truth crossing latency.",
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--zones", type=Path, required=True)
    parser.add_argument("--zone-key")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--confirmation-seconds", type=float, default=0.5)
    parser.add_argument("--vote-threshold", type=float, default=0.9)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    benchmark(args)
