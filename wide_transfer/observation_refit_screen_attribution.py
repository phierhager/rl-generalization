"""Compare the screen estimate and independent gain for deployed transport candidates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import observation_refit_challenge_development as study
from wide_transfer.observation_refit_challenge_report import DRAWS


BASE = 'observation-refit-challenge'


def replay(job):
    name, identity, previous = job
    design = import_module(name)
    family, law, draw = identity
    width = design.ceiling(family, law) - design.FAMILIES[family].baseline
    comparison = previous[study.FRESH]
    records = []
    for arm in (study.PROFILE,study.PAYOFF):
        signed = previous[arm]
        header, trace = study.collect(design,identity,arm)
        fingerprint = sha256(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if fingerprint != signed['trace_sha256'] or str(trace['scores']['final']['gain']) != signed['final']:
            raise ValueError('require the authenticated scientific outcome for each candidate screen')
        clock = header['clocks']['final']
        approvals = [trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= clock]
        if not trace['scores']['final']['active']:
            continue
        latest = max(approvals,key=lambda trial:trial['finish'])
        event = next((event for event in trace['binding_events'] if event['start']==latest['start']), None)
        if (latest['route'] != study.live.live.TAG or latest['start'] < header['switch']
                or not event or event['mode'] not in ('complete','partial')):
            continue
        values = dict(event['measured'])
        status = event['mode']
        if not {'fresh',status}<=values.keys():
            raise ValueError('every archived deployment here requires an independent nomination comparison against refitting')
        gain = float(signed['final'])-float(comparison['final'])
        screened = (values[status]-values['fresh'])/width
        records.append(dict(family=family,law=law,draw=draw,arm=arm,route=status,
                            trace_sha256=fingerprint,fresh_trace_sha256=comparison['trace_sha256'],
                            screen_difference=screened, independent_gain_difference=gain, optimism=screened-gain,
                            total_fit_and_screen=latest['fit_charge'], audit=latest['audit_charge'],
                            scoped_raw_loss=signed['assessment_loss']=='True', operating_raw_loss=signed['operating_loss']=='True'))
    return records


def jobs(directory):
    outcome = directory/f'{BASE}-arms.csv'
    receipt = read_json(directory/f'{BASE}-verification.json')
    if file_hash(outcome) != receipt['report']['files']['arms.csv']:
        raise ValueError('require the signed and independently verified source draws')
    rows={}
    with outcome.open(encoding='utf-8',newline='') as stream:
        for row in DictReader(stream):
            if row['law']=='observation':
                key=row['family'],row['law'],int(row['draw'])
                rows.setdefault(key,{})[row['arm']]=row
    roster = [(name,identity,rows[identity]) for name,identity in study.live.cases(DRAWS[0],len(DRAWS)) if identity[1]=='observation']
    if len(roster)!=72 or any(set(arms)!=set(study.ARMS) for _,_,arms in roster):
        raise ValueError('require six matched observation families and twelve draws per family')
    return roster


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        data=[row for group in pool.map(replay,jobs(args.source)) for row in group]
    write_csv(args.output,data)
