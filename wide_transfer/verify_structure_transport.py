"""Authenticate the successor on disclosed cases before selecting external families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import event_motion_development as motion
from wide_transfer import structure_transport_evaluation as study
from wide_transfer import transported_reply_development as reply
from wide_transfer import verify_observed_dynamics as predecessor
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.panel import REGIMES
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/structure-transport-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/structure-transport-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_STRUCTURE_TRANSPORT_FREEZE.md', '.github/workflows/wide-transfer-structure-transport-freeze.yml',
    'wide_transfer/verify_structure_transport.py', 'wide_transfer/structure_transport_evaluation.py',
    'wide_transfer/transported_reply_service.py', 'wide_transfer/transported_reply_development.py',
    'wide_transfer/structure-transport-disclosed-replays.json', 'wide_transfer/observed-dynamics-learner-lock.json',
    'wide_transfer/observed-dynamics-external-lock.json',
)
DRAW, NAMESPACE = 2100900, 'seal-structure-transport'
CASES = (
    *((family, law, DRAW) for family in (reply.NAMED, reply.ANONYMOUS, reply.MAILBOX, reply.mailbox.tasks.VORTEX,
                                        motion.first.TRAILER, motion.second.SLOSH)
      for law in (*REGIMES, 'aliased', 'misdirected')),
    *((predecessor.Disclosed.REFUSAL, law, DRAW) for law in OUTSIDE),
)


class Disclosed:
    REFUSAL = predecessor.Disclosed.REFUSAL
    reference = staticmethod(predecessor.Disclosed.reference)
    fixtures = {configuration: reply.fixture(configuration) for configuration in (reply.NAMED, reply.ANONYMOUS, reply.MAILBOX)}
    flow = SimpleNamespace(Episodes=reply.mailbox.Episodes, ceiling=reply.mailbox.ceiling, families=reply.mailbox.FAMILIES)
    fixtures[reply.mailbox.tasks.VORTEX] = flow, reply.mailbox.tasks.VORTEX
    FAMILIES = {**predecessor.Disclosed.FAMILIES,
                **{name: layout.families[family] for name, (layout, family) in fixtures.items()}}

    @classmethod
    def Episodes(cls, family, law, switch, seed):
        if family in cls.fixtures:
            layout, identity = cls.fixtures[family]
            return layout.Episodes(identity, law, switch, seed)
        return predecessor.Disclosed.Episodes(family, law, switch, seed)

    @classmethod
    def ceiling(cls, family, law):
        if family in cls.fixtures:
            layout, identity = cls.fixtures[family]
            return layout.ceiling(identity, law)
        return predecessor.Disclosed.ceiling(family, law)


def replay(identity):
    outcome = study.compare(Disclosed, identity, namespace=NAMESPACE)
    canonical = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    descriptions = {}
    for arm, row in outcome['arms'].items():
        if row.get('refused'):
            descriptions[arm] = row
            continue
        descriptions[arm] = dict(early=row['scores']['early']['gain'], final=row['scores']['final']['gain'],
                                 raw=row['any_raw_loss'], paid=row['paid_loss'], scope=row['scope_failure'],
                                 trials=[(trial['route'], trial['approval'], trial['transport_checks'],
                                          trial['transport_approval']) for trial in row['trials']])
    return dict(identity=identity, sha256=sha256(canonical).hexdigest(), outcomes=descriptions)


def manifest():
    previous = predecessor.verify()
    return dict(predecessor=previous, files={name: file_hash(ROOT / name) for name in SOURCES})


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
        runs = list(pool.map(replay, CASES))
    if args.prepare_replays:
        write_json(args.prepare_replays, runs)
    else:
        if json.loads(json.dumps(runs)) != read_json(REPLAYS):
            raise ValueError('hosted source replays differ from the sealed local records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=runs))


if __name__ == '__main__':
    main()
