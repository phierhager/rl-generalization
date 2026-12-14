"""Seal the public graph learner before choosing external task families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import public_cue_spin_external as spin
from wide_transfer import public_cue_transfer_external_panel as cue
from wide_transfer import public_graph_transfer_evaluation as study
from wide_transfer import public_segment_count_external as segment
from wide_transfer import verify_public_segment_count as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/public-role-graph-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/public-role-graph-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_PUBLIC_ROLE_GRAPH_FREEZE.md', '.github/workflows/wide-transfer-public-graph-freeze.yml',
    'wide_transfer/public_frame_partition.py', 'wide_transfer/public_role_graph.py',
    'wide_transfer/public_ordered_composition.py', 'wide_transfer/public_graph_transfer.py',
    'wide_transfer/public_graph_transfer_evaluation.py', 'wide_transfer/verify_public_role_graph.py',
    'wide_transfer/public-role-graph-disclosed-replays.json',
    'wide_transfer/public-segment-count-learner-lock.json', 'wide_transfer/public-segment-count-external-lock.json',
    'wide_transfer/public-cue-spin-external-lock.json', 'wide_transfer/public-cue-transfer-qualification-lock.json',
)
DRAW, NAMESPACE = 2076799, 'seal-public-role-graph'
CASES = (
    *((spin.__name__, spin.NAME, law, DRAW) for law in spin.regimes(spin.NAME)),
    *((cue.__name__, family, law, DRAW) for family in (cue.tasks.TELEGRAPH, cue.tasks.QUOTA)
      for law in ('stationary', 'observation', 'misdirected')),
    *((segment.__name__, segment.tasks.INTERFERENCE, law, DRAW) for law in segment.regimes(segment.tasks.INTERFERENCE)),
    (segment.__name__, segment.tasks.BUFFER, 'observation', DRAW),
    (segment.__name__, segment.tasks.CARRY, 'actions', DRAW),
    (segment.__name__, segment.tasks.CONTACT, 'dynamics', DRAW),
    (segment.__name__, segment.tasks.CONTACT, 'observation', DRAW),
    *((segment.__name__, segment.REFUSAL, law, DRAW) for law in segment.regimes(segment.REFUSAL)),
)


def replay(case):
    module, *identity = case
    record = study.compare(import_module(module), identity, namespace=NAMESPACE)
    blob = (json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    outcomes = {}
    for arm, result in record['arms'].items():
        if result.get('refused'):
            outcomes[arm] = result
        else:
            outcomes[arm] = dict(early=result['scores']['early']['gain'], final=result['scores']['final']['gain'],
                                 cumulative=result['cumulative_gain'], alarms=result['alarms'],
                                 trials=[(row['route'], row['approval'], row['graph_archive'], row['count_entry_repeats'])
                                         for row in result['trials']], renewals=len(result['sequence_renewals']))
    return dict(identity=case, sha256=sha256(blob).hexdigest(), outcomes=outcomes)


def manifest():
    predecessor = previous.verify()
    segment.lock()
    spin.lock()
    cue.lock()
    return dict(predecessor=predecessor, files={source: file_hash(ROOT / source) for source in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the role graph learner, disclosed replays or scorer changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument('--prepare-replays', type=Path)
    outputs.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    signature = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        replays = list(pool.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, replays)
    else:
        if json.loads(json.dumps(replays)) != read_json(REPLAYS):
            raise ValueError('the hosted disclosed replays differ from the frozen records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=replays))


if __name__ == '__main__':
    main()
