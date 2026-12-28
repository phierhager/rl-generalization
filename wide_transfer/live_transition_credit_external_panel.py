"""Register external environments after the authenticated transition learner seal."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer import live_transition_credit_external_tasks as tasks
from wide_transfer import live_transition_credit_study as study
from wide_transfer import verify_live_transition_credit as seal
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.live_transition_credit_evaluation import Evaluation
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


OSCILLATOR, PALLETS, RELAY, REFUSAL = ('oscillator_crosstalk_cancellation', 'stochastic_pallet_registration',
                                     'passive_delayed_relay', 'transition_credit_unprotected')
TASKS = {OSCILLATOR: tasks.VibrationCancellation, PALLETS: tasks.PalletRegistration, RELAY: tasks.PassiveRelay,
         REFUSAL: tasks.PassiveRelay}
FAMILIES = {name: Family(task.horizon, task.baseline, name!=REFUSAL) for name, task in TASKS.items()}
NOMINATIONS = {OSCILLATOR: 'objective', PALLETS: 'actions', RELAY: 'dynamics'}
NAMESPACE = study.NAMESPACE
BASE = 'live-transition-credit-external'
RECEIPT, LOCK = (ROOT/'wide_transfer'/f'{BASE}-{suffix}.json' for suffix in ('seal-receipt', 'lock'))
SOURCES = (
    'WIDE_TRANSFER_LIVE_TRANSITION_CREDIT_EXTERNAL.md',
    'wide_transfer/live_transition_credit_external_panel.py',
    'wide_transfer/live_transition_credit_external_tasks.py',
    f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-seal-receipt.json',
)


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, TASKS=TASKS, FAMILIES=FAMILIES):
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


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return, ceiling,
                   nominations=NOMINATIONS)


def manifest():
    learner = seal.verify()
    expected = dict(learner=learner, run=49134921842, artifact=16685175693,
                    sha256='f0f33d977898191e4fbc81ab53c6d3571cdd39cc5530a12cd4c39f28a748863b', replays=23)
    if read_json(RECEIPT) != expected:
        raise ValueError('the tasks must follow the independently authenticated hosted seal')
    return dict(learner=learner, sources={source:file_hash(ROOT/source) for source in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered environments or sealed learner changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, headroom.evidence(sys.modules[__name__]))
