"""Register four held-out mechanisms against the authenticated event learner."""

import argparse
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import event_motion_evaluation as study
from wide_transfer import event_motion_external_tasks as tasks
from wide_transfer import public_cue_transfer_external_panel as previous
from wide_transfer import verify_event_motion as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
BASE = 'event-motion-external'
RECEIPT = ROOT / f'wide_transfer/{BASE}-seal-receipt.json'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
SOURCES = (
    'WIDE_TRANSFER_EVENT_MOTION_EXTERNAL.md', '.github/workflows/wide-transfer-event-motion-external.yml',
    'wide_transfer/event_motion_external.py', 'wide_transfer/event_motion_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json',
    'wide_transfer/guarded-native-requirements.txt',
)
EXPECTED_SEAL = dict(artifact=16771748175, learner='9cbe4c0036ed96a7c5d0c2bedb1816f0bdcf5cddac8918fe5b1b45be513edad3',
                     replays=30, run=49323761973, sha256='7a65ec25f8dc381329c602f81c487d67349c9b770b32f6bef56925fcd5dc985c')
reference, witness = previous.reference, previous.witness


class Episodes(previous.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def regimes(family):
    return witnesses.LAWS if FAMILIES[family].qualified else OUTSIDE


def ceiling(family, _law):
    return TASKS[family].ceiling


def check_history_requirement():
    checkpoint, target = .29, .29
    needed = []
    for velocity in (-.19, .19):
        actions = set()
        for command in (KEEP, *DRIVE):
            position, speed = tasks.rail_motion(checkpoint, velocity, command, False)
            if abs(position - target) <= .078 and abs(speed) <= .088:
                actions.add(command)
        needed.append(actions)
    if not all(needed) or needed[0] & needed[1]:
        raise ValueError('the masked motion fixture must distinguish opposite controls at matched positions')

    stage = tasks.ReceiptReconciliation
    decisions = []
    for mapping in ((0, 1), (1, 0)):
        track = stage.remember(1, None, KEEP, 'observation')
        for ticket, slot in enumerate(mapping):
            track = stage.remember(stage.ISSUE + 2 * ticket + slot, track, DRIVE[slot], 'observation')
        for ticket in (1, 0):
            notice = stage.REPORT + 6 * ticket + 4 + ticket
            track = stage.remember(notice, track, KEEP, 'observation')
        decisions.append(stage.expert(stage.SETTLE, track, 'observation'))
    if decisions != list(DRIVE):
        raise ValueError('identical censored announcements must need different actions after different issue receipts')


def manifest():
    learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or learner != EXPECTED_SEAL['learner']:
        raise ValueError('verify the event learner seal before registering external families')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered families or protected witness evidence changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('select a registered family, law and source shard')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    engineering = operations.add_parser('headroom')
    engineering.add_argument('--output', type=Path, required=True)
    source = operations.add_parser('generate')
    source.add_argument('--family', required=True)
    source.add_argument('--law', required=True)
    source.add_argument('--shard', type=int, required=True)
    source.add_argument('--engineering', action='store_true')
    source.add_argument('--workers', type=int, default=2)
    source.add_argument('--output', type=Path, required=True)
    report = operations.add_parser('assemble')
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    settings = vars(parser.parse_args())
    operation = settings.pop('operation')
    design = import_module(__spec__.name)
    if operation == 'headroom':
        check_history_requirement()
        with patch.multiple(previous, TASKS=TASKS, FAMILIES=FAMILIES):
            previous.check_protection()
        output = settings['output']
        output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(output, witnesses.headroom(design))
        return
    with study.registration(design):
        (study.harness.generate if operation == 'generate' else study.harness.assemble)(**settings)


if __name__ == '__main__':
    main()
