"""Freeze the unchanged live motion learner before choosing new families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import randomized_motion_live_study as live
from wide_transfer import randomized_motion_transfer as study
from wide_transfer.verify import ROOT


BASE = 'randomized-motion-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
LIVE_VERIFICATION = ROOT / 'wide_transfer/randomized-motion-live-verification.json'
EXPECTED_LIVE = '0e17706fc4020c10f5d9a38fd2bd10f60503cbc76dac428b549b1d88e62e2086'
SOURCES = (
    'WIDE_TRANSFER_RANDOMIZED_MOTION_TRANSFER_FREEZE.md',
    '.github/workflows/wide-transfer-randomized-motion-transfer-freeze.yml',
    'wide_transfer/randomized_motion_transfer.py',
    'wide_transfer/verify_randomized_motion_transfer.py',
    f'wide_transfer/{BASE}-disclosed-replays.json',
    'wide_transfer/randomized-motion-live-lock.json',
    'wide_transfer/randomized-motion-live-verification.json',
    'wide_transfer/randomized-motion-live-verdict.json',
    'wide_transfer/guarded-native-requirements.txt',
)
NAMESPACE, DRAW = 'seal-live-randomized-motion-transfer', 2206999
CASES = tuple((row['task'], row['law'], DRAW) for row in live.matrix(1))


def replay(identity):
    design = live.panel(identity[0])
    result = study.compare(design, identity, namespace=NAMESPACE)
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    outcomes = {}
    for arm, trial in result['arms'].items():
        if trial.get('refused'):
            if trial['spent']:
                raise ValueError(f'unprotected refusal spent interactions at {identity}/{arm}')
            outcomes[arm] = dict(refused=True, spent=trial['spent'])
            continue
        if trial['paid_loss'] or trial['scope_failure']:
            raise ValueError(f'protected readiness failed at {identity}/{arm}')
        outcomes[arm] = dict(gain={phase: score['gain'] for phase, score in trial['scores'].items()},
                             attempts=[(fit['route'], fit['approval'], fit['clock_motion_status'], fit['fit_charge'])
                                       for fit in trial['trials']],
                             alarms=trial['alarms'], raw_loss=trial['any_raw_loss'])
    return dict(identity=identity, sha256=sha256(encoded).hexdigest(), outcomes=outcomes)


def manifest():
    with live.registration():
        signature = live.harness.seal()
    verified = read_json(LIVE_VERIFICATION)
    if signature != EXPECTED_LIVE or verified['registration'] != signature or verified['scientific_sources'] != 90:
        raise ValueError('verify the disclosed live comparison before sealing the external learner')
    return dict(live=signature, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen source or disclosed readiness records changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare-replays', type=Path)
    actions.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    seal = verify() if args.output else None
    if len(set(CASES)) != len(CASES) or len(CASES) != 15:
        raise ValueError('the readiness set must cover every disclosed law and refusal')
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, rows)
    else:
        if json.loads(json.dumps(rows)) != read_json(REPLAYS):
            raise ValueError('the hosted readiness replays differ from the original source records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=seal, replays=rows))


if __name__ == '__main__':
    main()
