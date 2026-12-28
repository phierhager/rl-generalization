"""Register independent environments after the authenticated terminal structure seal."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import discovery_reset_scope_study as scoped
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer import live_transition_credit_external_panel as native
from wide_transfer import scoped_feedback_portfolio as portfolio
from wide_transfer import terminal_structure_external_study as study
from wide_transfer import terminal_structure_external_tasks as tasks
from wide_transfer import verify_terminal_structure as seal
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_tasks import REVERSE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
NAMESPACE = study.NAMESPACE
BASE = 'terminal-structure-external'
RECEIPT = ROOT/'wide_transfer'/f'{BASE}-seal-receipt.json'
LOCK = ROOT/'wide_transfer'/'terminal-structure-qualification-lock.json'
SOURCES = (
    'WIDE_TRANSFER_TERMINAL_STRUCTURE_EXTERNAL.md', 'wide_transfer/terminal_structure_external_tasks.py',
    'wide_transfer/terminal_structure_external_panel.py', f'wide_transfer/{BASE}-seal-receipt.json',
    f'wide_transfer/{BASE}-headroom.csv', 'wide_transfer/terminal_structure_external_runner.py',
    '.github/workflows/wide-transfer-terminal-structure-qualification.yml',
)


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(scoped.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(native, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def Witness(family, law=None, diagnostic=()):
    return tasks.Witness(TASKS[family], law, diagnostic)


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = portfolio.Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return,
                             ceiling, nominations=NOMINATIONS)


def check_onsets():
    for family in NOMINATIONS:
        kind = TASKS[family]
        for law, pressure in (('aliased', 1), ('misdirected', 2)):
            payoffs = []
            for active in (False, True):
                task = kind(f'{NAMESPACE}:fault-clock:{family}', law)
                try:
                    task.reset_stratum('dynamics', active, pressure)
                    for _ in range(task.horizon):
                        _, value, done = task.step(REVERSE, 'dynamics', active)
                        if done:
                            payoffs.append(value)
                            break
                finally:
                    task.close()
            if len(payoffs) != 2 or not payoffs[0] >= kind.baseline > payoffs[1]:
                raise ValueError('adverse pressure must first take effect at the hidden edit')


def manifest():
    learner = seal.verify()
    expected = dict(learner=learner, run=49204005274, artifact=16712809610, replays=38,
                    sha256='0dccd401ef9213d5a3c7d408127db8dcd0c0d80bf469c6d22584ec19c63ad731')
    if read_json(RECEIPT) != expected:
        raise ValueError('verify the hosted terminal structure seal before qualifying independent tasks')
    return dict(learner=learner, sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered tasks or frozen learner changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    check_onsets()
    write_csv(output, headroom.evidence(sys.modules[__name__]))
