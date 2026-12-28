"""Authenticate checked reply composition before selecting new assessment tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import reply_composition_evaluation as study
from wide_transfer import structure_transport_external as queue
from wide_transfer import verify_structure_transport as predecessor
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/reply-composition-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/reply-composition-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_REPLY_COMPOSITION_FREEZE.md', '.github/workflows/wide-transfer-reply-composition-freeze.yml',
    'wide_transfer/verify_reply_composition.py', 'wide_transfer/reply_composition_evaluation.py',
    'wide_transfer/checked_reply_composition_service.py', 'wide_transfer/rapid_reply_rebinding.py',
    'wide_transfer/reply_composition.py', 'wide_transfer/reply-composition-disclosed-replays.json',
    'wide_transfer/structure-transport-learner-lock.json', 'wide_transfer/structure-transport-external-lock.json',
)
DRAW, NAMESPACE = 2101900, 'seal-checked-reply-composition'
CASES = (
    *((family, law, DRAW) for family, law, _ in predecessor.CASES),
    *((queue.tasks.QUEUE, law, DRAW) for law in (*REGIMES, 'aliased', 'misdirected')),
)


class Disclosed(predecessor.Disclosed):
    FAMILIES = {**predecessor.Disclosed.FAMILIES, queue.tasks.QUEUE: queue.FAMILIES[queue.tasks.QUEUE]}

    @classmethod
    def Episodes(cls, family, law, switch, seed):
        if family == queue.tasks.QUEUE:
            return queue.Episodes(family, law, switch, seed)
        return super().Episodes(family, law, switch, seed)

    @classmethod
    def ceiling(cls, family, law):
        if family == queue.tasks.QUEUE:
            return queue.ceiling(family, law)
        return super().ceiling(family, law)


def replay(identity):
    outcome = study.compare(Disclosed, identity, namespace=NAMESPACE)
    data = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    details = {}
    for name, row in outcome['arms'].items():
        if row.get('refused'):
            details[name] = row
            continue
        details[name] = dict(early=row['scores']['early']['gain'], final=row['scores']['final']['gain'],
                             raw=row['any_raw_loss'], paid=row['paid_loss'], scope=row['scope_failure'],
                             attempts=[(trial['route'], trial['approval'], trial['serialized_approval'],
                                        trial['paired_probe_episodes'], trial['short_frame_episodes'], trial['reused'])
                                       for trial in row['trials']])
    return dict(identity=identity, sha256=sha256(data).hexdigest(), outcomes=details)


def manifest():
    older = predecessor.verify()
    return dict(predecessor=older, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner, evaluator or disclosed evidence changed after sealing')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-replays', type=Path)
    mode.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    signature = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, rows)
    else:
        if json.loads(json.dumps(rows)) != read_json(REPLAYS):
            raise ValueError('hosted source replays differ from the sealed local source')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=rows))


if __name__ == '__main__':
    main()
