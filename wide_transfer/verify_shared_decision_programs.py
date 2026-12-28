"""Seal the shared-source program portfolio on disclosed replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import decision_program_evaluation as study
from wide_transfer import public_rooted_role_external as rooted
from wide_transfer import public_targeted_role_external as targeted
from wide_transfer import verify_public_programs as predecessor
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/shared-program-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/shared-program-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_SHARED_PROGRAM_FREEZE.md', '.github/workflows/wide-transfer-shared-program-freeze.yml',
    'wide_transfer/decision_program_portfolio.py', 'wide_transfer/decision_program_evaluation.py',
    'wide_transfer/public_takeaway_program.py', 'wide_transfer/public_takeaway_service.py',
    'wide_transfer/terminal_context_program.py', 'wide_transfer/command_pair_pressure_development.py',
    'wide_transfer/trailer_coordinate_development.py', 'wide_transfer/packed_motion_recoding.py',
    'wide_transfer/trailer_feedback_development.py', 'wide_transfer/trailer_feedback_service.py',
    'wide_transfer/shared-program-disclosed-replays.json', 'wide_transfer/verify_shared_decision_programs.py',
    'wide_transfer/checked-program-learner-lock.json', 'wide_transfer/checked-program-external-lock.json',
)
DRAW, NAMESPACE = 2095811, 'seal-shared-decision-programs'
CASES = (
    *((rooted.__name__, family, law, DRAW) for family in (rooted.tasks.NIM, rooted.tasks.TRAILER, rooted.tasks.HEDGE)
      for law in rooted.regimes(family)),
    *((rooted.__name__, rooted.tasks.MANIFOLD, law, DRAW) for law in ('stationary', 'objective', 'observation')),
    *((targeted.__name__, family, law, DRAW) for family, law in (
        (targeted.tasks.WINDING, 'observation'), (targeted.tasks.PLASTIC, 'actions'),
        (targeted.tasks.SEPARATOR, 'objective'), (targeted.tasks.FLUORESCENCE, 'stationary'))),
    *((rooted.__name__, rooted.REFUSAL, law, DRAW) for law in rooted.regimes(rooted.REFUSAL)),
)


def replay(case):
    module, *identity = case
    outcome = study.compare(import_module(module), identity, namespace=NAMESPACE)
    blob = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    records = {}
    for arm, row in outcome['arms'].items():
        if row.get('refused'):
            records[arm] = row
        else:
            records[arm] = dict(early=row['scores']['early']['gain'], final=row['scores']['final']['gain'],
                                 alarms=row['alarms'], exposed=row['exposed'], raw_loss=row['any_raw_loss'],
                                 paid_loss=row['paid_loss'], scope_failure=row['scope_failure'],
                                 trials=[(trial['route'], trial['approval'], trial['graph_archive']) for trial in row['trials']])
    return dict(identity=case, sha256=sha256(blob).hexdigest(), outcomes=records)


def manifest():
    base = predecessor.verify()
    rooted.lock()
    return dict(predecessor=base, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the shared portfolio, scorer, or disclosed replay changed after sealing')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--prepare-replays', type=Path)
    command.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    signature = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, results)
    else:
        if json.loads(json.dumps(results)) != read_json(REPLAYS):
            raise ValueError('the hosted source replays differ from the sealed local records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=results))


if __name__ == '__main__':
    main()
