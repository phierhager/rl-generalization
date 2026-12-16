"""Authenticate the live context-guided learner before choosing new families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import checked_completion_external as disclosed
from wide_transfer import clock_context_motion_evaluation as learner
from wide_transfer import clock_context_motion_study as development
from wide_transfer.verify import ROOT


BASE = 'clock-context-motion-live'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_CLOCK_CONTEXT_MOTION_LIVE_FREEZE.md',
    '.github/workflows/wide-transfer-clock-context-motion-live-freeze.yml',
    'wide_transfer/verify_clock_context_motion_live.py',
    'wide_transfer/clock_context_motion_evaluation.py',
    'wide_transfer/clock_context_motion_service.py',
    'wide_transfer/clock-context-motion-live-disclosed-replays.json',
    'wide_transfer/clock-context-motion-lock.json',
    'wide_transfer/clock-context-motion-verdict.json',
    'wide_transfer/checked-completion-external-panel-verdict.json',
    'wide_transfer/checked-completion-external-lock.json',
    'wide_transfer/guarded-native-requirements.txt',
)
NAMESPACE, DRAW = 'seal-live-context-guided-motion', 2198998
CASES = tuple((family, law, DRAW) for family in disclosed.FAMILIES for law in disclosed.regimes(family))


def replay(identity):
    result = learner.compare(disclosed, identity, namespace=NAMESPACE)
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    observations = {}
    for arm, outcome in result['arms'].items():
        if outcome.get('refused'):
            if outcome['spent']:
                raise ValueError(f'qualified refusal spent interactions at {identity}/{arm}')
            observations[arm] = dict(refused=True, spent=outcome['spent'])
            continue
        if outcome['scope_failure'] or outcome['paid_loss']:
            raise ValueError(f'protected service violated its operating floor at {identity}/{arm}')
        observations[arm] = dict(gain={clock: score['gain'] for clock, score in outcome['scores'].items()},
                                 raw_loss=outcome['any_raw_loss'], alarms=outcome['alarms'],
                                 scope=outcome['scope_failure'], paid=outcome['paid_loss'],
                                 attempts=[(trial['route'], trial['approval'], trial['clock_motion_status'],
                                            trial['fit_charge'], trial['audit_charge'])
                                           for trial in outcome['trials']])
    return dict(identity=identity, sha256=sha256(encoded).hexdigest(), outcomes=observations)


def manifest():
    with development.registration():
        fixed = development.harness.seal()
    return dict(previous=disclosed.lock(), development=fixed, files={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the context-guided source or disclosed replays changed after freeze')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_mutually_exclusive_group(required=True)
    operations.add_argument('--prepare-replays', type=Path)
    operations.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    signature = verify() if args.output else None
    if len(CASES) != 30 or len(CASES) != len(set(CASES)):
        raise ValueError('require all 30 real-clock disclosed aliases, edits and refusal cases')
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, rows)
    else:
        if json.loads(json.dumps(rows)) != read_json(REPLAYS):
            raise ValueError('the hosted live control histories differ from the preregistered source replays')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=rows))


if __name__ == '__main__':
    main()
