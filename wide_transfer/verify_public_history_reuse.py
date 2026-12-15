"""Authenticate public history reuse on disclosed tasks before selecting external ones."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import complete_cycle_reply_study as cycles
from wide_transfer import delayed_joint_reply_external as disclosed
from wide_transfer import delayed_motion_live_study as motion
from wide_transfer import public_history_reuse_portfolio as learner
from wide_transfer import verify_delayed_joint_reply_portfolio as predecessor
from wide_transfer.verify import ROOT


BASE = 'public-history-reuse'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
NAMESPACE = 'disclosed-scoped-preview-service-smoke'
SOURCE_DRAWS = {disclosed.tasks.NATIVE: 2221500, disclosed.tasks.FLOW: 2221501, disclosed.tasks.LATENT: 2221502}
CASES = tuple((family, law, draw) for family, draw in SOURCE_DRAWS.items() for law in disclosed.regimes(family))
CASES += tuple((motion.SHEAR, law, motion.ENGINEERING) for law in ('stationary', 'dynamics', 'objective'))
CASES += tuple((variant, law, cycles.ENGINEERING) for variant, law in
               product((cycles.ALIGNED, cycles.PADDED), ('dynamics', 'observation')))
SOURCES = (
    'WIDE_TRANSFER_PUBLIC_HISTORY_REUSE_FREEZE.md',
    '.github/workflows/wide-transfer-public-history-reuse-freeze.yml',
    'wide_transfer/public_history_reuse_portfolio.py',
    'wide_transfer/public_history_reuse_external_runner.py',
    'wide_transfer/verify_public_history_reuse.py',
    'wide_transfer/checked_preview_replay_service.py',
    'wide_transfer/preview_replay_development.py',
    'wide_transfer/preview_boundary_development.py',
    'wide_transfer/preview_probe_reuse_development.py',
    'wide_transfer/spaced_reply_live_development.py',
    'wide_transfer/spaced_reply_goal_development.py',
    'wide_transfer/spaced_reply_probe_development.py',
    'wide_transfer/complete-cycle-reply-verification.json',
    'wide_transfer/complete-cycle-reply-panel-verdict.json',
    'wide_transfer/complete-cycle-reply-lock.json',
    'wide_transfer/delayed-joint-reply-external-verification.json',
    'wide_transfer/delayed-joint-reply-external-lock.json',
    'wide_transfer/guarded-native-requirements.txt',
    'wide_transfer/recurrent-replication-native-requirements.txt',
    'wide_transfer/readout-boundary-native-requirements.txt',
    'wide_transfer/renewal-readout-native-requirements.txt',
    f'wide_transfer/{BASE}-disclosed-replays.json',
)


def replay(identity):
    task, law, draw = identity
    if task in cycles.TASKS:
        design, family = cycles.panel(task), cycles.FAMILY
    elif task == motion.SHEAR:
        design, family = motion.fixed.panel(task), task
    else:
        design, family = disclosed, task
    result = learner.compare(design, (family, law, draw), namespace=NAMESPACE)
    status = {}
    for arm, history in result['arms'].items():
        if history['paid_loss'] or history['scope_failure']:
            raise ValueError(f'protected service readiness failed at {identity}/{arm}')
        status[arm] = dict(gain={clock: score['gain'] for clock, score in history['scores'].items()},
                           trials=[(step['route'], step['approval'], step['fit_charge']) for step in history['trials']],
                           raw_loss=history['any_raw_loss'], alarms=history['alarms'])
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    return dict(identity=identity, sha256=sha256(encoded).hexdigest(), arms=status)


def manifest():
    previous = predecessor.verify()
    held_out = disclosed.lock()
    with cycles.registration():
        timing = cycles.harness.seal()
    for file, signature, count, field in (
            ('delayed-joint-reply-external-verification.json', held_out, 180, 'source_count'),
            ('complete-cycle-reply-verification.json', timing, 40, 'shards')):
        evidence = read_json(ROOT / 'wide_transfer' / file)
        if evidence['registration'] != signature or evidence[field] != count:
            raise ValueError(f'authenticate the completed evidence in {file} before freezing a new learner')
    return dict(previous=previous, held_out=held_out, timing=timing,
                files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen public-history learner or its disclosed evidence changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument('--prepare-replays', type=Path)
    targets.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    signature = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, CASES))
    accepted = {route for row in rows for route, approved, _ in row['arms'][learner.PRIMARY]['trials'] if approved}
    if not {learner.preview.TAG, learner.preview.delayed.TAG} <= accepted:
        raise ValueError('exercise both new admission routes in the disclosed readiness panel')
    path = args.prepare_replays if args.prepare_replays else args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_replays:
        write_json(path, rows)
    else:
        if json.loads(json.dumps(rows)) != read_json(REPLAYS):
            raise ValueError('hosted readiness differs from the recorded disclosed histories')
        write_json(path, dict(learner=signature, replays=rows))


if __name__ == '__main__':
    main()
