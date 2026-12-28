"""Seal the checked public-program portfolio on disclosed replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import public_program_evaluation as study
from wide_transfer import public_role_graph_external as graph
from wide_transfer import public_rooted_role_external as rooted
from wide_transfer import public_targeted_role_external as targeted
from wide_transfer import verify_rooted_roles as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/checked-program-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/checked-program-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_CHECKED_PROGRAM_FREEZE.md', '.github/workflows/wide-transfer-checked-program-freeze.yml',
    'wide_transfer/cyclic_motion.py', 'wide_transfer/cyclic_motion_service.py',
    'wide_transfer/cyclic_motion_fast_repair.py', 'wide_transfer/aggregate_fragment_credit.py',
    'wide_transfer/aggregate_fragment_service.py', 'wide_transfer/aggregate_fragment_fast_repair.py',
    'wide_transfer/public_graph_program.py',
    'wide_transfer/public_graph_program_service.py', 'wide_transfer/public_program_evaluation.py',
    'wide_transfer/checked-program-disclosed-replays.json', 'wide_transfer/verify_public_programs.py',
    'wide_transfer/rooted-role-learner-lock.json', 'wide_transfer/rooted-role-external-lock.json',
)
DRAW, NAMESPACE = 2094799, 'seal-checked-public-programs'
CASES = (
    *((targeted.__name__, family, law, DRAW) for family in (targeted.tasks.WINDING, targeted.tasks.PLASTIC,
                                                            targeted.tasks.SEPARATOR) for law in targeted.regimes(family)),
    (targeted.__name__, targeted.tasks.FLUORESCENCE, 'observation', DRAW),
    *((graph.__name__, graph.tasks.FANOUT, law, DRAW) for law in graph.regimes(graph.tasks.FANOUT)),
    *((rooted.__name__, family, law, DRAW) for family, law in rooted.NOMINATIONS.items()),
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
                                 alarms=row['alarms'], exposed=row['exposed'], raw_loss=row['raw_loss'],
                                 paid_loss=row['paid_loss'], scope_failure=row['scope_failure'],
                                 trials=[(trial['route'], trial['approval'], trial['graph_archive'])
                                         for trial in row['trials']])
    return dict(identity=case, sha256=sha256(blob).hexdigest(), outcomes=records)


def manifest():
    predecessor = previous.verify()
    rooted.lock()
    return dict(predecessor=predecessor, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the checked program portfolio, scorer or disclosed replay changed')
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
            raise ValueError('the hosted replays differ from the sealed local records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=results))


if __name__ == '__main__':
    main()
