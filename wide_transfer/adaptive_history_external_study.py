"""Qualify acquired event memory and terminal planning on newly registered families."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import adaptive_history_planning as learner
from wide_transfer import composed_feedback_external_study as previous
from wide_transfer import live_composed_feedback_study as development
from wide_transfer import live_transition_credit_study as cli
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import scoped_composed_feedback as baseline
from wide_transfer import scoped_feedback_external_study as shape


NAMESPACE = 'external-adaptive-history-planning'
DRAWS, ENGINEERING = tuple(range(2010600,2011112)), 2011199
SHARDS, ARMS = previous.SHARDS,previous.ARMS


def matrix(design, shards=SHARDS):
    with patch.object(shape,'NAMESPACE',NAMESPACE):
        return shape.matrix(design,shards)


def roster(design, family, law, shard, engineering=False):
    if family not in design.FAMILIES or law not in design.regimes(family) or not 0<=shard<SHARDS:
        raise ValueError('the assessment needs a registered family, law, and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def compare(panel,identity):
    family,law,draw = identity
    with baseline.configured():
        old = panel.case(*identity)
    with learner.configured():
        new = panel.case(*identity)
    control = baseline.base.CONTROL
    if old['arms'][control]!=new['arms'][control]:
        raise ValueError('the unchanged transition control must match on every evaluation')
    selected = baseline.base.PRIMARY
    arms = {development.OLD:old['arms'][selected],development.NEW:new['arms'][selected]}
    return dict(task=family,family=family,law=law,draw=draw,arms=arms,
                old_history=old['history_sha256'],new_history=new['history_sha256'])


def evaluate(identity, registration):
    design = import_module(registration)
    return compare(design.PANEL,identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=ARMS,matrix=partial(matrix,design),
                            case=partial(evaluate,registration=design.__name__))
    return patch.multiple(harness,SHARDS=SHARDS,trial=trial,seal=design.lock,roster=partial(roster,design),
                          cell=partial(previous.cell,design=design),verdict=partial(previous.verdict,design=design))


if __name__=='__main__':
    with patch.multiple(cli,registration=registration,matrix=matrix):
        cli.main()
