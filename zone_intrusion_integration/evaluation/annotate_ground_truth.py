"""Manually annotate entry/exit intervals from original video; no intrusion predictions shown."""
import argparse
import json
from pathlib import Path
from collections import OrderedDict
import cv2
import numpy as np
from .evaluation_common import load_inputs, zone_snapshot, fingerprint, save_json

class VideoReader:
    """Sequential decoding and bounded cache, including MPG with unreliable seek/count."""
    def __init__(self, path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError('Cannot open source video')
        self.next_id = 0
        self.cache = OrderedDict()
        self.cache_bytes = 0

    def get(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        if index < self.next_id:
            self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            self.next_id = 0
        while self.next_id <= index:
            ok, frame = self.cap.read()
            if not ok:
                raise EOFError(f'Cannot decode source frame {self.next_id}')
            k = self.next_id
            self.next_id += 1
            if k not in self.cache:
                self.cache[k] = frame
                self.cache_bytes += frame.nbytes
                while self.cache_bytes > 96 * 1024 * 1024 and len(self.cache) > 1:
                    _, old = self.cache.popitem(last=False)
                    self.cache_bytes -= old.nbytes
        return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--zones', type=Path, default=Path('zones.json'))
    p.add_argument('--zone-key')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    key = args.zone_key or args.video.stem
    records, zones, camera = load_inputs(args.predictions, args.zones, key)
    metadata = dict(video=args.video.name, camera_id=camera, zone_key=key,
                    predictions_sha256=fingerprint(args.predictions),
                    video_sha256=fingerprint(args.video),
                    zones=zone_snapshot(zones), frame_count=len(records),
                    policy='central_ground_position; boundary_inside; outside_to_inside; all_durations',
                    version=1)
    if args.output.exists():
        data = json.loads(args.output.read_text(encoding='utf-8'))
        if data['metadata'] != metadata:
            raise ValueError('Saved annotations belong to different video, predictions or zones')
        if data['complete']:
            print('Annotation is already marked complete. Resuming will mark it incomplete until you finish again.')
    else:
        data = dict(metadata=metadata, complete=False, cursor=0, events=[])
    data['complete'] = False
    events = data['events']
    frame_id = min(data['cursor'], len(records)-1)
    selected = 0
    show_tracks = False
    playing = False
    reader = VideoReader(args.video)
    frame = reader.get(frame_id)
    title = 'Ground truth | original video + zones'
    print('''\nCONTROLS (focus video window):
SPACE play/pause | A/D previous/next frame | J/L back/forward 10 | G go to frame
Z cycle zone | E mark entry | X mark exit (first outside frame)
T show/hide neutral track boxes | M map track IDs to an annotation
R remove annotation | V list annotations | S save | F finish reviewed video | Q quit/save
E/X/M/R/G prompt in PowerShell: click terminal to type, then click video window again.
Use independent names P1, P2... for physical people, not model IDs.
Do not annotate occupants already inside at frame 0 until they exit and enter again.
Record ALL visible entries, even short ones. Do not use predicted intrusion labels.
''')

    def save():
        data['cursor'] = frame_id
        save_json(args.output, data)

    def listing():
        for e in events:
            print(e['event_id'], e['person_id'], e['zone_id'], e['entry_frame'],
                  e['exit_frame'], 'IDs:', e['track_ids'])
        if not events:
            print('No annotated events')

    def get_event():
        listing()
        number = input('Event ID (e.g. GT001): ').strip()
        return next((e for e in events if e['event_id'] == number), None)

    def navigate(target):
        nonlocal frame_id, frame, playing
        target = max(0, min(len(records)-1, target))
        if target == frame_id:
            playing = False
            return
        frame = reader.get(target)
        frame_id = target

    def text(view, msg, x, y, color=(255,255,255), scale=.6):
        cv2.putText(view, msg, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 4, cv2.LINE_AA)
        cv2.putText(view, msg, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, min(frame.shape[1], 1280), min(frame.shape[0], 800))
    save()
    try:
        while True:
            if (frame.shape[1], frame.shape[0]) != zones[0].resolution:
                raise ValueError('Video resolution differs from saved zones')
            view = frame.copy()
            for i,z in enumerate(zones):
                pts = np.array(z.polygon, dtype=np.int32)
                color = (0,220,255) if i == selected else (255,180,50)
                cv2.polylines(view, [pts], True, color, 2)
                text(view, z.zone_id, max(0,int(pts[0,0])), max(22,int(pts[0,1])-5), color)
            if show_tracks:
                for person in records[frame_id]['people']:
                    x1,y1,x2,y2 = map(int, person['xyxy'])
                    cv2.rectangle(view,(x1,y1),(x2,y2),(210,210,210),1)
                    text(view, f"ID {person['track_id']}",max(0,x1),max(20,y1-5))
            t = records[frame_id]['timestamp'] - records[0]['timestamp']
            text(view,f'Frame {frame_id}/{len(records)-1} | {t:.3f}s | {zones[selected].zone_id}',10,24)
            text(view,f'{"PLAY" if playing else "PAUSE"} | Events: {len(events)} | Tracks: {"ON" if show_tracks else "OFF"}',10,49)
            text(view,'SPACE play | A/D frame | J/L +/-10 | Z zone | E entry | X exit',10,74,scale=.48)
            text(view,'T IDs | M map | V list | R remove | F finish | Q save/quit',10,96,scale=.48)
            cv2.imshow(title, view)
            dt = records[min(frame_id+1,len(records)-1)]['timestamp']-records[frame_id]['timestamp']
            k = cv2.waitKey(max(1,int(dt*1000)) if playing else 35) & 255
            if k == 255:
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if playing:
                    navigate(frame_id+1)
                continue
            c = chr(k).lower()
            if c == ' ':
                playing = not playing
                continue
            playing = False
            if c in ('a','d','j','l'):
                navigate(frame_id + {'a':-1,'d':1,'j':-10,'l':10}[c])
            elif c == 'g':
                try: navigate(int(input('Go to frame: ')))
                except ValueError: print('Invalid frame')
            elif c == 'z': selected = (selected+1)%len(zones)
            elif c == 't': show_tracks = not show_tracks
            elif c == 'v': listing()
            elif c == 'e':
                if frame_id == 0:
                    print('Initial occupancy excluded. Mark an actual later crossing.'); continue
                person = input('Manual person ID (e.g. P1): ').strip()
                zone = zones[selected].zone_id
                if not person or any(e['person_id']==person and e['zone_id']==zone and e['exit_frame'] is None for e in events):
                    print('Blank person or existing open interval'); continue
                n = max((int(e['event_id'][2:]) for e in events), default=0)+1
                events.append(dict(event_id=f'GT{n:03d}',person_id=person,zone_id=zone,
                                   entry_frame=frame_id,exit_frame=None,track_ids=None))
                print('Entry saved. Map IDs later with M.'); save()
            elif c == 'x':
                person = input('Manual person ID to close: ').strip()
                e = next((e for e in events if e['person_id']==person and e['zone_id']==zones[selected].zone_id and e['exit_frame'] is None),None)
                if e is None or frame_id <= e['entry_frame']:
                    print('No matching open entry or invalid exit'); continue
                e['exit_frame'] = frame_id; save(); print('Exit saved')
            elif c == 'm':
                e = get_event()
                if e is None: print('Unknown event'); continue
                answer = input('Observed model track IDs (comma separated), NONE if definitely untracked, blank to cancel: ').strip()
                if not answer: continue
                try:
                    ids = [] if answer.upper()=='NONE' else sorted(set(map(int,answer.split(','))))
                    e['track_ids'] = ids; save()
                except ValueError: print('Invalid IDs')
            elif c == 'r':
                e = get_event()
                if e is not None and input('Delete? [y/N] ').lower()=='y': events.remove(e); save()
            elif c == 's': save(); print('Saved draft')
            elif c == 'f':
                if frame_id != len(records)-1:
                    print('Review to the last frame first.'); continue
                if any(e['track_ids'] is None for e in events):
                    print('Map all events (M), using NONE only if truly no track exists.'); continue
                if input('Have you reviewed the ENTIRE original video, all zones, and checked identity mappings? [y/N] ').lower()!='y': continue
                # Check that JSONL covers the entire decoded video, not a truncated inference run.
                try: reader.get(len(records))
                except EOFError: pass
                else: print('JSONL ends before video ends; use complete predictions.'); continue
                for e in events:
                    if e['exit_frame'] is None: e['exit_frame'] = len(records)
                data['complete'] = True; save(); print('Ground truth finalized:',args.output); break
            elif c == 'q' or k == 27: break
    finally:
        save()
        reader.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
