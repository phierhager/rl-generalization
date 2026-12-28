"""Seal targeted protected role discovery before selecting new families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import public_cue_spin_external as spin
from wide_transfer import public_role_graph_external as graph
from wide_transfer import public_segment_count_external as segment
from wide_transfer import public_targeted_role_evaluation as study
from wide_transfer import verify_public_role_graph as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/targeted-role-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/targeted-role-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_TARGETED_ROLE_FREEZE.md', '.github/workflows/wide-transfer-targeted-role-freeze.yml',
    'wide_transfer/public_partial_roles.py', 'wide_transfer/public_role_interventions.py',
    'wide_transfer/public_targeted_role_transfer.py', 'wide_transfer/public_targeted_role_evaluation.py',
    'wide_transfer/verify_targeted_roles.py', 'wide_transfer/targeted-role-disclosed-replays.json',
    'wide_transfer/public-role-graph-learner-lock.json', 'wide_transfer/public-role-graph-external-lock.json',
)
DRAW, NAMESPACE = 2086799, 'seal-targeted-public-role-evidence'
CASES = (
    *((spin.__name__, spin.NAME, law, DRAW) for law in spin.regimes(spin.NAME)),
    *((graph.__name__, graph.tasks.LINKAGE, law, DRAW) for law in graph.regimes(graph.tasks.LINKAGE)),
    *((graph.__name__, family, law, DRAW) for family, law in graph.NOMINATIONS.items() if family != graph.tasks.LINKAGE),
    (segment.__name__, segment.tasks.INTERFERENCE, 'objective', DRAW),
    (segment.__name__, segment.tasks.CONTACT, 'observation', DRAW),
    *((graph.__name__, graph.REFUSAL, law, DRAW) for law in graph.regimes(graph.REFUSAL)),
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
                                 alarm=row['alarm'], exposed=row['exposed'], raw_loss=row['raw_loss'],
                                 paid_loss=row['paid_loss'], scope_failure=row['scope_failure'],
                                 targeted=sum(trial['targeted'] is True for trial in row['trials']),
                                 trials=[(trial['route'], trial['approval'], trial['graph_archive'])
                                         for trial in row['trials']])
    return dict(identity=case, sha256=sha256(blob).hexdigest(), outcomes=outcomes)


def manifest():
    predecessor = previous.verify()
    graph.lock()
    return dict(predecessor=predecessor, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the targeted role learner, scorer or disclosed replay changed')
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
