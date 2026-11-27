"""Replay the original bounding-box intrusion engine and score manually annotated entry events."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median, mean
from time import perf_counter_ns
from ..intrusion import PerceptionIntrusionBridge
from .evaluation_common import load_inputs, zone_snapshot, fingerprint, save_json


def metrics(tp, fp, fn):
    precision = tp/(tp+fp) if tp+fp else None
    recall = tp/(tp+fn) if tp+fn else None
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def timing(values):
    if not values:
        return None
    ordered = sorted(values)
    def pct(p):
        i = (len(ordered)-1)*p
        low = int(i)
        return ordered[low]+(ordered[min(low+1,len(ordered)-1)]-ordered[low])*(i-low)
    return dict(samples=len(values), mean_ms=mean(values), median_ms=median(values),
                p95_ms=pct(.95), p99_ms=pct(.99), max_ms=max(values))


def validate_truth(data, records, zones, camera, args, key):
    if not data.get('complete'):
        raise ValueError('Ground truth is a draft. Finish annotation (F) first.')
    m = data['metadata']
    if (m['version'] != 1 or m['camera_id'] != camera or m['zone_key'] != key or
        m['predictions_sha256'] != fingerprint(args.predictions) or
        m['zones'] != zone_snapshot(zones) or m['frame_count'] != len(records)):
        raise ValueError('Ground truth and input predictions/zones do not match')
    truth = data['events']
    zone_ids = {z.zone_id for z in zones}
    seen = set()
    for e in truth:
        if e['event_id'] in seen or not e['person_id'] or e['zone_id'] not in zone_ids:
            raise ValueError(f'Invalid or duplicate annotation: {e}')
        seen.add(e['event_id'])
        if not (isinstance(e['entry_frame'],int) and isinstance(e['exit_frame'],int) and
                0 < e['entry_frame'] < e['exit_frame'] <= len(records)):
            raise ValueError(f'Invalid interval: {e}')
        ids = e['track_ids']
        if not isinstance(ids,list) or any(type(i) is not int for i in ids) or len(set(ids))!=len(ids):
            raise ValueError(f'Unresolved/invalid identity mapping: {e}')
        # A mapped ID must appear somewhere in or immediately around the interval.
        # Manual association, not automatic identity inference.
        t0 = records[e['entry_frame']]['timestamp'] - args.early_tolerance
        t1 = records[min(e['exit_frame'],len(records)-1)]['timestamp'] + args.exit_grace
        observed = {p['track_id'] for r in records if t0 <= r['timestamp'] <= t1 for p in r['people']}
        if not set(ids).issubset(observed):
            raise ValueError(f'Mapped track ID not observed around {e["event_id"]}; check mapping')
    for i,e in enumerate(truth):
        for f in truth[i+1:]:
            if max(e['entry_frame'],f['entry_frame']) < min(e['exit_frame'],f['exit_frame']):
                if e['person_id']==f['person_id'] and e['zone_id']==f['zone_id']:
                    raise ValueError('Overlapping truth intervals for the same person and zone')
                if e['person_id']!=f['person_id'] and set(e['track_ids']) & set(f['track_ids']):
                    raise ValueError('Same track ID mapped to different people at overlapping times')
    return truth


def match_events(truth, predictions, records, early, late, exit_grace):
    ts = [r['timestamp'] for r in records]
    end = ts[-1] + median([b-a for a,b in zip(ts,ts[1:])])
    # Match at most one alert per human entry; maximize number of valid matches.
    # Tie preference is closest estimated entry time; this is not a global min-cost solver.
    edges = []
    for g in truth:
        entry = ts[g['entry_frame']]
        exit_t = ts[g['exit_frame']] if g['exit_frame'] < len(ts) else end
        candidates = [j for j,p in enumerate(predictions)
                      if p['zone_id']==g['zone_id'] and p['track_id'] in g['track_ids']
                      and entry-early <= p['confirmed_time_s'] <= min(entry+late,exit_t+exit_grace)]
        candidates.sort(key=lambda j:(abs(predictions[j]['entry_time_s']-entry), j))
        edges.append(candidates)
    owner = {}
    def assign(i, visited):
        for j in edges[i]:
            if j in visited: continue
            visited.add(j)
            if j not in owner or assign(owner[j],visited):
                owner[j] = i
                return True
        return False
    for i in sorted(range(len(truth)),key=lambda i:(len(edges[i]),truth[i]['entry_frame'])):
        assign(i,set())
    match = {i:j for j,i in owner.items()}
    rows = []
    for i,g in enumerate(truth):
        j = match.get(i)
        pred = predictions[j] if j is not None else None
        entry = ts[g['entry_frame']]
        exit_t = ts[g['exit_frame']] if g['exit_frame']<len(ts) else end
        rows.append(dict(result='TP' if pred else 'FN',event_id=g['event_id'],person_id=g['person_id'],
                         zone_id=g['zone_id'],truth_entry_frame=g['entry_frame'],truth_exit_frame=g['exit_frame'],
                         duration_s=exit_t-entry, mapped_ids=','.join(map(str,g['track_ids'])),
                         predicted_track_id=pred['track_id'] if pred else None,
                         predicted_entry_frame=pred['entry_frame'] if pred else None,
                         confirmed_frame=pred['confirmed_frame'] if pred else None,
                         delay_ms=(pred['confirmed_time_s']-entry)*1000 if pred else None,
                         candidate_count=len(edges[i])))
    for j,p in enumerate(predictions):
        if j not in owner:
            rows.append(dict(result='FP',event_id=None,person_id=None,zone_id=p['zone_id'],
                             predicted_track_id=p['track_id'],predicted_entry_frame=p['entry_frame'],
                             confirmed_frame=p['confirmed_frame']))
    return rows


def csv_write(path, rows, fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--zones',type=Path,default=Path('zones.json'))
    p.add_argument('--zone-key')
    p.add_argument('--ground-truth',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--confirmation-seconds',type=float,default=0.5)
    p.add_argument('--vote-threshold',type=float,default=.9)
    p.add_argument('--early-tolerance',type=float,default=.1)
    p.add_argument('--late-tolerance',type=float,default=1.5)
    p.add_argument('--exit-grace',type=float,default=.25)
    p.add_argument('--repeats',type=int,default=5)
    args=p.parse_args()
    if args.repeats<1 or any(not math.isfinite(x) or x<0 for x in (args.early_tolerance,args.late_tolerance,args.exit_grace)):
        p.error('Positive repeats and finite nonnegative tolerances required')
    data=json.loads(args.ground_truth.read_text(encoding='utf-8'))
    key=args.zone_key or data['metadata']['zone_key']
    records,zones,camera=load_inputs(args.predictions,args.zones,key)
    truth=validate_truth(data,records,zones,camera,args,key)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    methods=('bbox',)
    active=[any(person['track_id'] is not None for person in r['people']) for r in records]
    all_times={m:[] for m in methods}; active_times={m:[] for m in methods}; outputs={}
    def replay(method, measure):
        bridge=PerceptionIntrusionBridge({camera:zones}, args.confirmation_seconds,args.vote_threshold)
        events=[]; times=[]
        for record in records:
            if measure:
                t0=perf_counter_ns(); new=bridge.process_record(record); times.append((perf_counter_ns()-t0)/1e6)
            else: new=bridge.process_record(record)
            events.extend(new)
        return events,times
    for m in methods: outputs[m],_=replay(m,False)
    if any(e.get('method') != 'foot_point' for e in outputs['bbox']):
        raise ValueError('Expected original foot_point event method')
    for i in range(args.repeats):
        for m in methods:
            events,times=replay(m,True)
            if events!=outputs[m]: raise RuntimeError('Non-deterministic replay')
            all_times[m].extend(times); active_times[m].extend(t for t,a in zip(times,active) if a)
    summary=dict(camera_id=camera,zone_key=key,frames=len(records),ground_truth_events=len(truth),
                 policy=data['metadata']['policy'],
                 unmapped_because_untracked=sum(not g['track_ids'] for g in truth),
                 confirmation_seconds=args.confirmation_seconds,vote_threshold=args.vote_threshold,
                 early_tolerance_s=args.early_tolerance,
                 late_tolerance_s=args.late_tolerance,exit_grace_s=args.exit_grace,repeats=args.repeats,
                 methods={})
    table=[]
    for m in methods:
        events=outputs[m]
        rows=match_events(truth,events,records,args.early_tolerance,args.late_tolerance,args.exit_grace)
        c=Counter(r['result'] for r in rows)
        scores=metrics(c['TP'],c['FP'],c['FN'])
        per_zone={}
        for z in zones:
            counts=Counter(r['result'] for r in rows if r['zone_id']==z.zone_id)
            per_zone[z.zone_id]=metrics(counts['TP'],counts['FP'],counts['FN'])
        delays=[r['delay_ms'] for r in rows if r['result']=='TP']
        short=[r for r in rows if r['result']!='FP' and r['duration_s']<args.confirmation_seconds]
        summary['methods'][m]=dict(**scores,alerts=len(events),per_zone=per_zone,
            delay_from_manual_entry_ms=timing(delays),processing_latency_ms=timing(all_times[m]),
            latency_with_tracked_people_ms=timing(active_times[m]),
            short_entries=len(short),short_entries_detected=sum(r['result']=='TP' for r in short),
            ambiguous_truth_candidates=sum(r.get('candidate_count',0)>1 for r in rows))
        table.append(dict(method=m,**scores,alerts=len(events),mean_latency_ms=mean(all_times[m]),
                          p95_latency_ms=timing(all_times[m])['p95_ms'],
                          mean_detection_delay_ms=mean(delays) if delays else None))
        csv_write(args.output_dir/f'{m}_events.csv',events,['camera_id','zone_id','track_id','method','entry_frame','confirmed_frame','entry_time_s','confirmed_time_s'])
        csv_write(args.output_dir/f'{m}_matches.csv',rows,['result','event_id','person_id','zone_id','truth_entry_frame','truth_exit_frame','duration_s','mapped_ids','predicted_track_id','predicted_entry_frame','confirmed_frame','delay_ms','candidate_count'])
    csv_write(args.output_dir/'metrics.csv',table,list(table[0]))
    save_json(args.output_dir/'evaluation_summary.json',summary)
    print(json.dumps(summary,indent=2,allow_nan=False))
    print('Saved results:',args.output_dir)


if __name__=='__main__':
    main()
