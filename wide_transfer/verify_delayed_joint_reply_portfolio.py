"""Authenticate the protected portfolio before selecting new evaluation families."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import delayed_joint_reply_portfolio as portfolio
from wide_transfer import delayed_motion_live_study as live
from wide_transfer.verify import ROOT


BASE = 'delayed-joint-reply'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
LIVE_RECEIPT = 'wide_transfer/delayed-motion-live-verification.json'
LIVE_SEAL = 'e03e20686f8202a0fc9b1013775de2cb46654ecda73c0d5fa97f649e45d1f111'
NAMESPACE, DRAW = 'seal-delayed-motion-and-joint-replies', 2215999
TERNARY = live.live.fixed.TERNARY
CASES = tuple((row['task'], row['law'], DRAW) for row in live.matrix(1))
CASES += tuple((TERNARY, law, DRAW) for law in live.LAWS[live.EMITTER])
SOURCES = (
    'WIDE_TRANSFER_DELAYED_JOINT_REPLY_FREEZE.md',
    '.github/workflows/wide-transfer-delayed-joint-reply-freeze.yml',
    'wide_transfer/delayed_joint_reply_portfolio.py',
    'wide_transfer/delayed_joint_reply_external_runner.py',
    'wide_transfer/verify_delayed_joint_reply_portfolio.py',
    f'wide_transfer/{BASE}-disclosed-replays.json',
    'wide_transfer/delayed-motion-live-lock.json',
    'wide_transfer/delayed-motion-live-verdict.json',
    LIVE_RECEIPT,
    'wide_transfer/public_joint_reply_live_service.py',
    'wide_transfer/public_joint_reply_development.py',
    'wide_transfer/public_joint_reply_commitments.py',
    'wide_transfer/public_joint_reply_archive.py',
    'wide_transfer/public-joint-reply-live-development-dec15.csv',
    'wide_transfer/guarded-native-requirements.txt',
)


def replay(identity):
    design = live.live.fixed.recent if identity[0] == TERNARY else live.fixed.panel(identity[0])
    result = portfolio.compare(design, identity, namespace=NAMESPACE)
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    outcomes = {}
    for arm, trial in result['arms'].items():
        if trial.get('refused'):
            if trial['spent']:
                raise ValueError(f'a refusal spent interactions at {identity}/{arm}')
            outcomes[arm] = dict(refused=True, spent=trial['spent'])
            continue
        if trial['paid_loss'] or trial['scope_failure']:
            raise ValueError(f'protected readiness failed at {identity}/{arm}')
        outcomes[arm] = dict(gain={phase: score['gain'] for phase, score in trial['scores'].items()},
                             attempts=[(fit['route'], fit['approval'], fit['clock_motion_status'], fit['joint_reply'],
                                        fit['fit_charge']) for fit in trial['trials']],
                             alarms=trial['alarms'], raw_loss=trial['any_raw_loss'])
    return dict(identity=identity, sha256=sha256(encoded).hexdigest(), outcomes=outcomes)


def manifest():
    with live.registration():
        signature = live.harness.seal()
    evidence = read_json(ROOT / LIVE_RECEIPT)
    if signature != LIVE_SEAL or evidence['registration'] != signature or evidence['sources'] != 72:
        raise ValueError('verify the disclosed live assessment before sealing the portfolio')
    return dict(live=signature, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the source or disclosed reproducibility records differ from their freeze')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destinations = parser.add_mutually_exclusive_group(required=True)
    destinations.add_argument('--prepare-replays', type=Path)
    destinations.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    signature = verify() if args.output else None
    if len(CASES) != 25 or len(set(CASES)) != len(CASES):
        raise ValueError('cover all 25 disclosed conditions exactly once')
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(replay, CASES))
    accepted = {route for row in rows for route, approved, _, _, _ in
                row['outcomes'][portfolio.PRIMARY].get('attempts', ()) if approved}
    if not {portfolio.coded.TAG, portfolio.replies.TAG} <= accepted:
        raise ValueError('readiness must exercise both checked routes')
    if args.prepare_replays:
        write_json(args.prepare_replays, rows)
    else:
        if json.loads(json.dumps(rows)) != read_json(REPLAYS):
            raise ValueError('the hosted readiness replay differs from the recorded evidence')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=rows))


if __name__ == '__main__':
    main()
