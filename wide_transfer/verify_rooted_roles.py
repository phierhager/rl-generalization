"""Seal passive and direct rooted policies on disclosed replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import public_cue_spin_external as spin
from wide_transfer import public_role_graph_external as graph
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import public_targeted_role_external as targeted
from wide_transfer import verify_targeted_roles as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/rooted-role-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/rooted-role-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_ROOTED_ROLE_FREEZE.md', '.github/workflows/wide-transfer-rooted-role-freeze.yml',
    'wide_transfer/public_tree_effects.py', 'wide_transfer/public_rooted_composition.py',
    'wide_transfer/public_rooted_role_transfer.py', 'wide_transfer/public_rooted_role_evaluation.py',
    'wide_transfer/verify_rooted_roles.py', 'wide_transfer/rooted-role-disclosed-replays.json',
    'wide_transfer/targeted-role-learner-lock.json', 'wide_transfer/targeted-role-external-lock.json',
)
DRAW, NAMESPACE = 2088799, 'seal-rooted-role-composition'
CASES = (
    *((graph.__name__, graph.tasks.FANOUT, law, DRAW) for law in graph.regimes(graph.tasks.FANOUT)),
    *((graph.__name__, graph.tasks.LINKAGE, law, DRAW) for law in graph.regimes(graph.tasks.LINKAGE)),
    (spin.__name__, spin.NAME, 'stationary', DRAW),
    (spin.__name__, spin.NAME, 'observation', DRAW),
    *((targeted.__name__, family, law, DRAW) for family, law in targeted.NOMINATIONS.items()),
    *((targeted.__name__, targeted.REFUSAL, law, DRAW) for law in targeted.regimes(targeted.REFUSAL)),
)


def replay(case):
    module, *identity = case
    result = study.compare(import_module(module), identity, namespace=NAMESPACE)
    blob = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    outcomes = {}
    for arm, row in result['arms'].items():
        if row.get('refused'):
            outcomes[arm] = row
        else:
            outcomes[arm] = dict(early=row['scores']['early']['gain'], final=row['scores']['final']['gain'],
                                 alarms=row['alarms'], exposed=row['exposed'], raw_loss=row['raw_loss'],
                                 paid_loss=row['paid_loss'], scope_failure=row['scope_failure'],
                                 trials=[(trial['route'], trial['approval'], trial['graph_archive'], trial['tree_mode'])
                                         for trial in row['trials']])
    return dict(identity=case, sha256=sha256(blob).hexdigest(), outcomes=outcomes)


def manifest():
    predecessor = previous.verify()
    targeted.lock()
    return dict(predecessor=predecessor, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the rooted learner, scorer or disclosed replay changed')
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
