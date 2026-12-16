"""Run the frozen evidence allocation and readout portfolio on a registered design."""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import public_history_reuse_external_runner as runner
from wide_transfer import return_probe_structure_portfolio as portfolio


ARMS, SHARDS = portfolio.ARMS, 8
DRAWS, ENGINEERING = tuple(range(2241000, 2241512)), 2240999
harness = runner.harness


def evaluate_case(design_name, identity):
    return portfolio.compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(portfolio.cell, design), verdict=partial(portfolio.verdict, design))


if __name__ == '__main__':
    with patch.object(runner, 'registration', registration):
        runner.main()
