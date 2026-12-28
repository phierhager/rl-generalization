"""Replay the original stack-objective preservation failure with a fresh-fit challenge."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import observation_refit_challenge_development as challenge


BASE = 'observation-payoff-binding-live'
FAMILY, LAW = 'irreversible_delayed_stack_moment', 'objective'


def digest(trace):
    return sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def replay(job):
    draw, signed = job
    identity = FAMILY, LAW, draw
    old = challenge.live
    rows, shared = [], None
    for arm in (old.FRESH, old.PAYOFF, challenge.PAYOFF):
        method = challenge.FreshChallenge(old.PAYOFF) if arm == challenge.PAYOFF else None
        header, trace = old.collect(old.controls, identity, arm, method=method)
        if shared is not None and header != shared:
            raise ValueError('replay the same task and registered assessment clocks')
        shared = header
        wire = digest(trace)
        if arm in signed and wire != signed[arm]:
            raise ValueError('the original signed preservation trial did not reproduce')
        candidates = [event for event in trace['binding_events'] if event['start'] >= header['switch']]
        stages = [trial for trial in trace['trials'] if trial['start'] >= header['switch'] and trial['approval']]
        scores = trace['scores']
        rows.append(dict(family=FAMILY, law=LAW, draw=draw, arm=arm, trace_sha256=wire,
                         scientific_replay=arm in signed, proposals=' '.join(event['mode'] for event in candidates),
                         screened=','.join(':'.join(values[0] for values in event['measured']) for event in candidates),
                         first_approval=min((item['finish']-header['switch'] for item in stages), default=None),
                         early=scores['early']['gain'], sampled=scores['sampled']['gain'], final=scores['final']['gain'],
                         cumulative=trace['cumulative_gain']))
    return rows


def jobs(root):
    p = root/f'{BASE}-arms.csv'
    verification=read_json(root/f'{BASE}-verification.json')
    if file_hash(p)!=verification['report']['files']['arms.csv']:
        raise ValueError('require the authenticated predecessor outcomes')
    with p.open(newline='',encoding='utf-8') as file:
        rows={}
        for row in DictReader(file):
            if (row['family'],row['law'])==(FAMILY,LAW) and row['arm'] in (challenge.live.FRESH,challenge.live.PAYOFF):
                rows.setdefault(int(row['draw']),{})[row['arm']]=row['trace_sha256']
    if set(rows)!=set(range(2290800,2290808)) or any(len(arms)!=2 for arms in rows.values()):
        raise ValueError('require all eight signed objective-edit draws and both original arms')
    return tuple(sorted(rows.items()))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output,[row for group in pool.map(replay,jobs(args.source)) for row in group])
