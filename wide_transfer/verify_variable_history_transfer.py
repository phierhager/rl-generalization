"""Reproduce the fixed learner on disclosed histories before choosing any new task."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import asynchronous_signal_rebinding_study as rebound
from wide_transfer import public_history_reuse_external as disclosed
from wide_transfer import variable_history_transfer_portfolio as learner
from wide_transfer.envelope_panel import Family
from wide_transfer.verify import ROOT


BASE = 'variable-history-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
NAMESPACE = 'disclosed-variable-history-readiness'
DRAW = 2227300
EVENT = learner.candidate.event
ACOUSTIC, REFUSAL = rebound.ACOUSTIC, rebound.REFUSAL
EXTERNAL_REPORT = 'wide_transfer/public-history-reuse-external-verification.json'
REBIND_REPORT = 'wide_transfer/asynchronous-signal-rebinding-verification.json'
CASES = tuple((clock, family, law, DRAW) for clock, family, law in
              product(('fixed', 'variable'), EVENT.JITTERED, ('stationary', 'observation', 'actions')))
CASES += tuple(('disclosed', family, law, DRAW) for family in (ACOUSTIC, REFUSAL)
               for law in disclosed.regimes(family))
CASES += tuple(('disclosed', family, law, DRAW) for family, law in
               product((disclosed.tasks.CONTACT, disclosed.tasks.NATIVE), ('stationary', 'dynamics', 'actions')))
SOURCES = (
    'WIDE_TRANSFER_VARIABLE_HISTORY_FREEZE.md',
    '.github/workflows/wide-transfer-variable-history-freeze.yml',
    'wide_transfer/checked_variable_history_service.py',
    'wide_transfer/event_boundary_development.py',
    'wide_transfer/event_preview_replay_development.py',
    'wide_transfer/balanced-event-boundary-development.csv',
    'wide_transfer/event-preview-replay-development.csv',
    'wide_transfer/variable_history_transfer_portfolio.py',
    'wide_transfer/variable_history_transfer_runner.py',
    'wide_transfer/verify_variable_history_transfer.py',
    'wide_transfer/public-history-reuse-external-lock.json', EXTERNAL_REPORT,
    'wide_transfer/asynchronous-signal-rebinding-lock.json', REBIND_REPORT,
    'wide_transfer/asynchronous-signal-rebinding-verdict.json',
    f'wide_transfer/{BASE}-disclosed-replays.json',
    *tuple(f'wide_transfer/{name}-native-requirements.txt' for name in
           ('recurrent-replication', 'readout-boundary', 'renewal-readout')),
    'wide_transfer/guarded-native-requirements.txt',
)


def panel(clock):
    if clock == 'disclosed':
        return disclosed
    if clock == 'fixed':
        return EVENT.design
    variant = EVENT.panel(True)
    families = {name: Family(task.horizon, task.baseline, True) for name, task in EVENT.JITTERED.items()}
    return SimpleNamespace(**vars(variant), FAMILIES=families, REFUSAL=REFUSAL)


def replay(identity):
    clock, family, law, draw = identity
    result = learner.compare(panel(clock), (family, law, draw), namespace=f'{NAMESPACE}:{clock}')
    replays = {}
    for arm, outcome in result['arms'].items():
        if family == REFUSAL:
            if outcome != dict(refused=True, spent=0):
                raise ValueError('a disclosed refusal control took a task action')
            replays[arm] = outcome
            continue
        if outcome['paid_loss'] or outcome['scope_failure']:
            raise ValueError(f'protected readiness failed at {identity}/{arm}')
        replays[arm] = dict(alarms=outcome['alarms'], raw_loss=outcome['any_raw_loss'],
                            gains={phase: score['gain'] for phase, score in outcome['scores'].items()},
                            releases=[(trial['route'], trial['start'], trial['fit_charge'], trial['audit_charge'])
                                      for trial in outcome['trials'] if trial['approval']],
                            repair=any(trial.get('public_history_status') == 'decision_rebound' and trial['approval']
                                       and trial['start'] >= result['switch'] for trial in outcome['trials']))
    payload = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), arms=replays)


def manifest():
    previous = disclosed.lock()
    with rebound.registration():
        rebinding = rebound.harness.seal()
    for file, lock, shards, exact in ((EXTERNAL_REPORT, previous, 240, 100), (REBIND_REPORT, rebinding, 36, 84)):
        report = read_json(ROOT / file)
        if (report['registration'], report['shards'], report['byte_exact']) != (lock, shards, exact):
            raise ValueError(f'authenticate the preceding evidence in {file} before freezing')
    return dict(previous=previous, rebinding=rebinding, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the variable-history learner or its preregistered evidence changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--prepare-replays', type=Path)
    options.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    seal = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, CASES))
    routes = {tag for row in rows for tag, *_ in row['arms'][learner.PRIMARY].get('releases', ())}
    if not (set(learner.ROUTES.values()) <= routes and any(row['arms'][learner.PRIMARY].get('repair') for row in rows)):
        raise ValueError('disclosed readiness must exercise both routes and one complete signal repair')
    target = args.prepare_replays or args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_replays:
        write_json(target, rows)
    elif json.loads(json.dumps(rows)) == read_json(REPLAYS):
        write_json(target, dict(learner=seal, replays=rows))
    else:
        raise ValueError('hosted readiness differs from the recorded disclosed histories')


if __name__ == '__main__':
    main()
