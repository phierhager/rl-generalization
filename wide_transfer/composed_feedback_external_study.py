"""Score the sealed composed feedback portfolio on subsequently registered families."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import live_composed_feedback_study as development
from wide_transfer import live_transition_credit_study as cli
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import scoped_feedback_external_study as earlier
from wide_transfer import scoped_feedback_portfolio as legacy
from wide_transfer.study import upper_binomial


NAMESPACE = 'external-live-composed-feedback'
DRAWS, ENGINEERING = tuple(range(2006600, 2007112)), 2007199
SHARDS = 4
ARMS = development.ARMS


def matrix(design, shards=SHARDS):
    with patch.object(earlier,'NAMESPACE',NAMESPACE):
        return earlier.matrix(design,shards)


def roster(design, family, law, shard, engineering=False):
    if family not in design.FAMILIES or law not in design.regimes(family) or not 0<=shard<SHARDS:
        raise ValueError('the assessment needs a registered family, law, and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def evaluate(identity, registration):
    design = import_module(registration)
    with patch.object(development,'PANEL',design.PANEL):
        return development.case(identity)


def cell(rows, arm, design):
    with patch.object(development,'REFUSAL',design.REFUSAL):
        result = development.cell(rows,arm)
    if not design.FAMILIES[result['family']].qualified:
        result['refusal_upper'] = upper_binomial(result['draws']-result['refused'],result['draws'],earlier.TAIL)
    return result


def verdict(cells, design):
    labels = {development.NEW:legacy.PRIMARY,development.OLD:legacy.CONTROL}
    return earlier.verdict([dict(row,arm=labels[row['arm']]) for row in cells],design)


def registration(design):
    trial = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES},
                            ARMS=ARMS,matrix=partial(matrix,design),
                            case=partial(evaluate,registration=design.__name__))
    return patch.multiple(harness,SHARDS=SHARDS,trial=trial,seal=design.lock,roster=partial(roster,design),
                          cell=partial(cell,design=design),verdict=partial(verdict,design=design))


if __name__=='__main__':
    with patch.multiple(cli,registration=registration,matrix=matrix):
        cli.main()
