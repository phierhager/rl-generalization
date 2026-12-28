"""Measure acquisition stages on authenticated checked-motion and reply replays."""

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
from wide_transfer import event_motion_evidence_diagnostics as trace
from wide_transfer import observed_dynamics_evaluation as study
from wide_transfer import observed_dynamics_external as design
from wide_transfer import observed_dynamics_service as learner


STAGES = (
    ('reply_frame', learner.named.overlap, 'layout', bool),
    ('named_replies', learner.reply_budget, 'short', bool),
    ('anonymous_replies', learner, 'anonymous_survey', bool),
    ('named_goal_credit', learner.named.overlap, 'learn_goals', lambda result: bool(result[0])),
    ('anonymous_goal_credit', learner.anonymous, 'fit_goals', lambda result: bool(result[0])),
    ('reply_candidate', learner, 'reply_candidate', lambda result: bool(result[0])),
    ('reply_archive', learner, 'reuse_anonymous_goal', bool),
    ('motion_frame', learner.motion.events, 'identify', bool),
    ('current_motion', learner.motion.events, 'fit', lambda result: result[1] is not None),
    ('motion_history', learner.motion.history, 'fit', bool),
)
COLLECT = study.collect


def case(source):
    family, law, draw = source['family'], source['law'], int(source['draw'])
    measured = {arm: Counter() for arm in study.ARMS}

    def collect(task, family, law, switch, seed, arm, *, fragment_transformations):
        with ExitStack() as observers:
            for name, module, function, supported in STAGES:
                instrumented = trace.observer(getattr(module, function), name, supported, measured[arm])
                observers.enter_context(patch.object(module, function, instrumented))
            return COLLECT(task, family, law, switch, seed, arm, fragment_transformations=fragment_transformations)

    with patch.object(study, 'collect', collect):
        outcome = study.compare(design, (family, law, draw))
    canon = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if sha256(canon).hexdigest() != source['sha256']:
        raise ValueError('stage instrumentation must reproduce the authenticated outcome')
    rows = []
    for arm, counts in measured.items():
        trajectory = outcome['arms'][arm]
        if trajectory.get('refused'):
            continue
        stages = {f'{key}_{suffix}': counts[f'{key}_{suffix}'] for key, *_ in STAGES
                  for suffix in ('checked', 'supported')}
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **stages,
                         route=trajectory['trials'][0]['route'], initial=trajectory['initial'] is not None,
                         recertified=trajectory['recertified'], active=trajectory['scores']['final']['active']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signed-replays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--engineering', action='store_true')
    args = parser.parse_args()
    with args.signed_replays.open(newline='') as source:
        rows = [row for row in DictReader(source) if row['engineering'] == str(args.engineering)]
    expected = 30 if args.engineering else 60
    if len(rows) != expected or len({(row['family'], row['law'], row['draw']) for row in rows}) != expected:
        raise ValueError('use the complete preselected replay sample')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(case, rows, chunksize=1) for row in group])
