"""Shared helpers for one-video ground truth and evaluation."""
import hashlib
import json
from pathlib import Path
from ..intrusion import load_zones


def fingerprint(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_inputs(predictions, zones_file, zone_key):
    with Path(predictions).open(encoding='utf-8') as f:
        records = [json.loads(line) for line in f]
    if len(records) < 2:
        raise ValueError('Need at least two frame records')
    camera = records[0]['camera_id']
    zones = load_zones(zones_file, zone_key=zone_key)[zone_key]
    for i, r in enumerate(records):
        if r['frame_id'] != i or r['camera_id'] != camera:
            raise ValueError('Evaluation requires one complete video, with ordered frame IDs starting at 0')
        if tuple(r['frame_size']) != zones[0].resolution:
            raise ValueError('Frame size differs from zone configuration')
        if i and r['timestamp'] <= records[i-1]['timestamp']:
            raise ValueError('Timestamps must strictly increase')
    return records, zones, camera


def zone_snapshot(zones):
    return [{'zone_id': z.zone_id, 'resolution': list(z.resolution), 'polygon': z.polygon}
            for z in zones]


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)
