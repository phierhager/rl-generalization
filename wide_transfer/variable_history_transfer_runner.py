"""Seal the variable-history comparison separately from its transfer families."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_history_reuse_external_runner as prior
from wide_transfer import variable_history_transfer_portfolio as portfolio


ARMS, SHARDS = portfolio.ARMS, 8
DRAWS, ENGINEERING = tuple(range(2228000, 2228512)), 2227999
harness = prior.harness


def evaluate_case(design_name, identity):
    return portfolio.compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(portfolio.cell, design), verdict=partial(portfolio.verdict, design))


if __name__ == '__main__':
    with patch.object(prior, 'registration', registration):
        prior.main()
