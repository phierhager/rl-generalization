"""Separate detection, protected repair and renewed admission in signed event histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_pending_event_study as study


def stages(sample):
    family, law, draw = sample['family'], sample['law'], int(sample['draw'])
    if not study.FAMILIES[family].qualified:
        return []
    captured = []
    original = study.live.clocks.Evaluation.case

    def capture(evaluator, *identity):
        full = original(evaluator,*identity)
        captured.append(full)
        return full

    with patch.object(study.live.clocks.Evaluation,'case',capture):
        row = study.case((family,law,draw))
    encoded = (json.dumps(row,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if sha256(encoded).hexdigest()!=sample['sha256']:
        raise ValueError('timing attribution must reproduce the signed scientific outcome')
    history, = captured
    result = []
    change, early = history['switch'],history['early_clock']
    for arm,outcome in history['arms'].items():
        alarms = [event['time'] for event in outcome['alarms'] if event['time']>=change]
        first_alarm = min(alarms,default=None)
        attempts = outcome['receipt']['attempts']
        repaired = next((attempt for attempt in attempts if attempt['start']>=change and attempt['approved']),None)
        if repaired is None:
            result.append(dict(family=family,law=law,draw=draw,arm=arm,first_alarm=first_alarm-change if alarms else None,
                               recertified=False,initial=attempts[0]['approved']))
            continue
        evidence,audit = repaired['fitted'],repaired['audit']
        result.append(dict(family=family,law=law,draw=draw,arm=arm,first_alarm=first_alarm-change if alarms else None,
                           recertified=True,initial=attempts[0]['approved'],start=repaired['start']-change,
                           recertified_at=repaired['finish']-change,fitting=evidence['fit_charge'],
                           admission=audit['finish']-audit['start'],before_early=repaired['finish']<=early,
                           archive=evidence.get('coherent_repair',{}).get('selected') is not None))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replays',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    with args.replays.open(newline='') as handle:
        samples = list(DictReader(handle))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output,[row for result in pool.map(stages,samples) for row in result])
