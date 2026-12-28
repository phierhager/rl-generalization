"""Seal event and motion-history learning on public development replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import event_motion_development as disclosure
from wide_transfer import event_motion_evaluation as study
from wide_transfer import public_program_external as programs
from wide_transfer import public_rooted_role_external as rooted
from wide_transfer import shared_program_external as assessed
from wide_transfer import verify_shared_decision_programs as predecessor
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/event-motion-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/event-motion-disclosed-replays.json'
SOURCES = (
    'WIDE_TRANSFER_EVENT_MOTION_FREEZE.md', '.github/workflows/wide-transfer-event-motion-freeze.yml',
    'wide_transfer/event_motion_service.py', 'wide_transfer/event_motion_evaluation.py',
    'wide_transfer/event_segmented_feedback.py', 'wide_transfer/event_motion_observer.py',
    'wide_transfer/motion_target_geometry.py', 'wide_transfer/event_motion_development.py',
    'wide_transfer/event-motion-disclosed-replays.json', 'wide_transfer/verify_event_motion.py',
    'wide_transfer/shared-program-learner-lock.json', 'wide_transfer/shared-program-external-lock.json',
)
DRAW, NAMESPACE = 2096821, 'seal-event-motion-history'
FAMILIES = (disclosure.first.TRAILER, disclosure.second.SLOSH)
ORDINARY = 'stationary', 'dynamics', 'observation', 'objective', 'actions'
CASES = (
    *(('irregular', family, law, DRAW) for family in FAMILIES for law in (*ORDINARY, 'aliased', 'misdirected')),
    *(('regular', family, law, DRAW) for family in FAMILIES for law in ('stationary', 'dynamics', 'observation')),
    *((rooted.__name__, family, law, DRAW) for family, law in (
        (rooted.tasks.NIM, 'stationary'), (rooted.tasks.NIM, 'misdirected'),
        (rooted.tasks.HEDGE, 'objective'), (rooted.tasks.MANIFOLD, 'observation'))),
    *((programs.__name__, family, law, DRAW) for family, law in (
        (programs.tasks.SOCCER, 'objective'), (programs.tasks.BASIS, 'actions'),
        (programs.tasks.LINEAGE, 'observation'), (programs.tasks.SLOSH, 'dynamics'))),
    *((programs.__name__, programs.REFUSAL, law, DRAW) for law in programs.regimes(programs.REFUSAL)),
)


class Layout(disclosure.Layout):
    def __init__(self, jitter):
        super().__init__(jitter)
        self.FAMILIES = self.families


def replay(case):
    name, *identity = case
    design = Layout(name == 'irregular') if name in ('irregular', 'regular') else import_module(name)
    outcome = study.compare(design, identity, namespace=f'{NAMESPACE}:{name}')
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
    assessed.lock()
    return dict(predecessor=base, files={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the event learner, scorer or disclosed replay changed after sealing')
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
            raise ValueError('hosted source replays differ from the sealed local records')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=signature, replays=results))


if __name__ == '__main__':
    main()
