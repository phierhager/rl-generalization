"""Count acquired evidence on the preselected authenticated replay sample."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from csv import DictReader
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_motion_evaluation as study
from wide_transfer import event_motion_external as design
from wide_transfer import event_motion_service as models


STAGES = (
    ('frame', models.events, 'identify', bool),
    ('current_state', models.events, 'fit', lambda result: result[1] is not None),
    ('history_state', models.history, 'fit', bool),
    ('settled_target', models.geometry, 'settled_targets', bool),
    ('goal_credit', models.events, 'goals', lambda result: bool(result[0])),
    ('reused_goal', models, 'recheck', bool),
)
COLLECT = study.collect


def observer(original, name, supported, counts):
    @wraps(original)
    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        counts[f'{name}_checked'] += 1
        counts[f'{name}_supported'] += int(supported(result))
        return result

    return observed


def case(source):
    family, law, draw = source['family'], source['law'], int(source['draw'])
    measured = {arm: Counter() for arm in study.ARMS}

    def collect(task, family, law, switch, seed, arm, *, fragment_transformations):
        with ExitStack() as observer_stack:
            for name, module, function, supported in STAGES:
                instrumented = observer(getattr(module, function), name, supported, measured[arm])
                observer_stack.enter_context(patch.object(module, function, instrumented))
            return COLLECT(task, family, law, switch, seed, arm, fragment_transformations=fragment_transformations)

    with patch.object(study, 'collect', collect):
        result = study.compare(design, (family, law, draw))
    canonical = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if sha256(canonical).hexdigest() != source['sha256']:
        raise ValueError('instrumentation must reproduce the original authenticated outcome')
    rows = []
    for arm, counts in measured.items():
        trial = result['arms'][arm]
        if trial.get('refused'):
            continue
        attempts = trial['trials']
        stats = {f'{key}_{suffix}': counts[f'{key}_{suffix}'] for key, *_ in STAGES for suffix in ('checked', 'supported')}
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **stats,
                         first=attempts[0]['route'], initial=trial['initial'] is not None,
                         repair=trial['recertified'], active=trial['scores']['final']['active']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signed-replays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--engineering', action='store_true')
    args = parser.parse_args()
    with args.signed_replays.open(newline='') as source:
        rows = list(DictReader(source))
    samples = [row for row in rows if row['engineering'] == str(args.engineering)]
    expected = 30 if args.engineering else 60
    if len(samples) != expected or len({(row['family'], row['law'], row['draw']) for row in samples}) != expected:
        raise ValueError('use the complete, preselected independent sample')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(case, samples, chunksize=1) for row in group])
