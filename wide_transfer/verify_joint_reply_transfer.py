"""Seal the live joint-pattern portfolio before selecting new task families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import joint_reply_transfer_runner as study
from wide_transfer import reply_pattern_development as disclosed
from wide_transfer import witness_audit_boundary as diagnostic
from wide_transfer.verify import ROOT


BASE = 'joint-reply-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
DIAGNOSTIC = ROOT / 'wide_transfer/witness-audit-boundary-verification.json'
SOURCE_PANELS = {**disclosed.PANELS, disclosed.concurrent.REFUSAL: disclosed.concurrent}
DRAW = 2245800
CASES = tuple((family, law, draw) for family, panel in SOURCE_PANELS.items()
              for law, draw in product(panel.regimes(family), (DRAW,)))
SOURCES = (
    'WIDE_TRANSFER_JOINT_REPLY_FREEZE.md', '.github/workflows/wide-transfer-joint-reply-freeze.yml',
    'wide_transfer/joint_reply_transfer_runner.py', 'wide_transfer/reply_pattern_live_development.py',
    'wide_transfer/reply_pattern_development.py', 'wide_transfer/verify_joint_reply_transfer.py',
    'wide_transfer/reply-pattern-live-development.csv', 'wide_transfer/reply-pattern-query-budget.csv',
    'wide_transfer/reply-pattern-live-fit-budget.csv', REPLAYS.relative_to(ROOT).as_posix(),
    DIAGNOSTIC.relative_to(ROOT).as_posix(),
)


def reproduce(identity):
    return study.compare(SOURCE_PANELS[identity[0]], identity, namespace='disclosed-joint-reply-transfer-readiness')


def readiness(rows):
    found = {(row['family'], row['law'], row['draw']) for row in rows}
    if found != set(CASES) or len(rows) != len(CASES):
        raise ValueError('reproduce the complete disclosed engineering roster')
    if any(set(row['arms']) != set(study.ARMS) for row in rows):
        raise ValueError('include all three frozen arms in every engineering history')
    protected = [row for row in rows if row['family'] != disclosed.concurrent.REFUSAL]
    control = [row for row in rows if row['family'] == disclosed.concurrent.REFUSAL]
    if any(trace['paid_loss'] or trace['scope_failure'] for row in protected for trace in row['arms'].values()):
        raise ValueError('the new path must remain inside the protected scope')
    if any(not trace['refused'] or trace['spent'] for row in control for trace in row['arms'].values()):
        raise ValueError('the missing-protection controls must refuse before any interaction')
    if not all(any(row['arms'][arm]['joint_reply_patterns']['nominations'] for row in protected)
               for arm in (study.SHORT, study.PRIMARY)):
        raise ValueError('exercise the added joint reply route at both fixed budgets')


def manifest():
    previous = read_json(DIAGNOSTIC)
    lock = diagnostic.lock()
    if (previous['registration'] != lock or previous['matched_draws'] != 7680 or previous['shards'] != 120
            or previous['byte_exact'] != previous['histories']):
        raise ValueError('authenticate and replay the independent timing diagnostic first')
    return dict(previous=lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the joint-pattern learner or its preceding evidence has changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_mutually_exclusive_group(required=True)
    command.add_argument('--prepare-replays', action='store_true')
    command.add_argument('--seal', action='store_true')
    command.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        readiness(read_json(REPLAYS))
        write_json(LOCK, manifest())
    else:
        seal = verify() if args.output else None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            reports = list(pool.map(reproduce, CASES))
        readiness(reports)
        if args.prepare_replays:
            write_json(REPLAYS, reports)
        else:
            if json.loads(json.dumps(reports)) != read_json(REPLAYS):
                raise ValueError('the hosted complete histories differ from the sealed reference')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, dict(learner=seal, replays=reports))
