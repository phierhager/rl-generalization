"""Register independent task mechanisms after the hosted composed feedback seal."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import composed_feedback_external_study as study
from wide_transfer import composed_feedback_external_tasks as tasks
from wide_transfer import discovery_reset_scope_study as scoped
from wide_transfer import interventional_motion_external_headroom as headroom
from wide_transfer import live_transition_credit_external_panel as native
from wide_transfer import scoped_feedback_portfolio as portfolio
from wide_transfer import verify_composed_feedback as seal
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


TASKS, NOMINATIONS, REFUSAL = tasks.TASKS, tasks.NOMINATIONS, tasks.REFUSAL
FAMILIES = {name:Family(task.horizon,task.baseline,name!=REFUSAL) for name,task in TASKS.items()}
NAMESPACE = study.NAMESPACE
BASE = 'composed-feedback-external'
RECEIPT, LOCK = (ROOT/'wide_transfer'/f'{BASE}-{suffix}.json' for suffix in ('seal-receipt','lock'))
SOURCES = ('WIDE_TRANSFER_COMPOSED_FEEDBACK_EXTERNAL.md',
           'wide_transfer/composed_feedback_external_tasks.py','wide_transfer/composed_feedback_external_panel.py',
           f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json')


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(scoped.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(native,TASKS=TASKS,FAMILIES=FAMILIES):
            super().__init__(family,law,switch,seed)


def Witness(family, law=None, diagnostic=()):
    return tasks.Witness(TASKS[family],law,diagnostic)


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family,law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = portfolio.Evaluation(NAMESPACE,FAMILIES,regimes,Episodes,reference,witness,floor,raw_return,ceiling,
                               nominations=NOMINATIONS)


def manifest():
    learner = seal.verify()
    expected = dict(learner=learner, run=49155958906,artifact=16694200429,replays=20,sha256='202cf9da25f62ff88e04c0da6aed80276036a079c2ea0f6abc651c108f6b72cb')
    if read_json(RECEIPT)!=expected:
        raise ValueError('external task selection needs the authenticated hosted learner seal')
    return dict(learner=learner,sources={name:file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK)!=manifest():
        raise ValueError('the registered environments or sealed feedback learner changed')
    return file_hash(LOCK)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom',type=Path,required=True)
    target = parser.parse_args().headroom
    target.parent.mkdir(parents=True,exist_ok=True)
    write_csv(target,headroom.evidence(sys.modules[__name__]))
