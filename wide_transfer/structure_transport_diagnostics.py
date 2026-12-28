"""Measure transport and acquisition stages on authenticated source replays."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_motion_evidence_diagnostics as instrumentation
from wide_transfer import observed_dynamics_diagnostics as prior
from wide_transfer import structure_transport_evaluation as study
from wide_transfer import structure_transport_external as design
from wide_transfer import transported_reply_service as reply


STAGES = (*prior.STAGES, ('cross_readout_binding', reply, 'recheck', bool))
COLLECT = study.collect


def case(source):
    family, law, draw = source['family'], source['law'], int(source['draw'])
    counters = {arm: Counter() for arm in study.ARMS}

    def collect(task, family, law, switch, seed, arm, *, fragment_transformations):
        with ExitStack() as monitors:
            for stage, module, function, supported in STAGES:
                wrapped = instrumentation.observer(getattr(module, function), stage, supported, counters[arm])
                monitors.enter_context(patch.object(module, function, wrapped))
            return COLLECT(task, family, law, switch, seed, arm, fragment_transformations=fragment_transformations)

    with patch.object(study, 'collect', collect):
        outcome = study.compare(design, (family, law, draw))
    canonical = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if sha256(canonical).hexdigest() != source['sha256']:
        raise ValueError('stage instrumentation changed the signed source record')
    rows = []
    for arm, counts in counters.items():
        trajectory = outcome['arms'][arm]
        if trajectory.get('refused'):
            continue
        trial, *repairs = trajectory['trials']
        after = [case for case in repairs if case['start'] >= outcome['switch']]
        alarms = [time - outcome['switch'] for time, _ in trajectory['alarms'] if time >= outcome['switch']]
        stages = {f'{stage}_{suffix}': counts[f'{stage}_{suffix}'] for stage, *_ in STAGES
                  for suffix in ('checked', 'supported')}
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **stages,
                         initial_route=trial['route'], first_alarm=min(alarms) if alarms else None,
                         approved_repairs=sum(case['approval'] for case in after),
                         transport_checks=sum(case['transport_checks'] for case in after),
                         transport_approvals=sum(case['transport_approval'] for case in after),
                         postedit_fit=sum(case['fit_charge'] for case in after),
                         early=trajectory['scores']['early']['gain'], final=trajectory['scores']['final']['gain']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signed-replays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    with args.signed_replays.open(newline='') as source:
        replays = [row for row in DictReader(source) if row['engineering'] == 'False']
    if len(replays) != 60 or len({(row['family'], row['law'], row['draw']) for row in replays}) != 60:
        raise ValueError('the complete preselected scientific replay roster is required')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(case, replays, chunksize=1) for row in batch]
    if len(rows) != 224:
        raise ValueError('expect full protected arm diagnostics and four unprotected refusal cases')
    write_csv(args.output, rows)
