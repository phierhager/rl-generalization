"""Separate stable public reply roles from stable payoff roles in disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import write_csv
from wide_transfer import completed_window_command_repair as recovery
from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS
from wide_transfer.lease_retention_tasks import DRIVE


panel = recovery.monitor.disclosed
FAMILIES = panel.tasks.INSPECTION, panel.tasks.TRIMMING
NAMESPACE = 'disclosed-matched-reply-role-payoff-challenge'


def undo_swap(command):
    return DRIVE[1 - DRIVE.index(command)] if command in DRIVE else command


class SplitPayoffEpisodes(panel.Episodes):
    """Swap sensing commands while keeping the original command names at payment."""

    def __init__(self, family, law, switch, seed):
        super().__init__(family, law, switch, seed)
        task = self.task
        ordinary = task.update

        def split(command, regime, active):
            if regime != 'actions' or not active or task.age not in task.requests or command not in DRIVE:
                return ordinary(command, regime, active)
            if family == panel.tasks.INSPECTION:
                correct_before = task.correct
                target = task.modes[task.requests[task.age]]
                ordinary(command, regime, active)
                task.correct = correct_before + (undo_swap(command) == COMMANDS[target])
            else:
                target = task.strain(task.current, False)
                ordinary(command, regime, active)
                task.fitted[-1] = (COMMANDS.index(undo_swap(command)) - target) % 3

        task.update = split


def compare(identity):
    family, law, draw = identity
    forks = SimpleNamespace(**dict(vars(panel), Episodes=SplitPayoffEpisodes))
    cases = [('shared_command_roles', panel), ('separate_commitment_roles', forks)]
    rows, shared = [], None
    for world, design in cases:
        with recovery.checked_recovery(watch_commands=True, repair_frame=True, repair_commands=True) as telemetry:
            record = recovery.monitor.portfolio.run(design, identity, recovery.monitor.portfolio.REBIND, NAMESPACE)
        arm, = record.pop('arms').values()
        if shared is not None and shared != record:
            raise ValueError('match both worlds at the same sampled edit and clocks')
        shared = record
        frame, markers, roles = telemetry
        edit = record['switch']
        first = min(((when - edit, reason) for when, reason in arm['alarms'] if when >= edit), default=(None, None))
        repairs = [trial['finish'] - edit for trial in arm['trials'] if trial['approval'] and trial['start'] >= edit]
        rows.append(dict(family=family, law=law, draw=draw, world=world, **frame, **markers, **roles,
                         alarm=first[0], cause=first[1], repair=min(repairs, default=None),
                         early=arm['scores']['early']['gain'], final=arm['scores']['final']['gain'],
                         raw=arm['any_raw_loss'], paid=arm['paid_loss'], scope=arm['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=16, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    cases = product(FAMILIES, ('actions',), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
