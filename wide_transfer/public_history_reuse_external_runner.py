"""Freeze the public-history comparison independently of its evaluation families."""

import argparse
from functools import partial
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import delayed_joint_reply_external_runner as prior
from wide_transfer import public_history_reuse_portfolio as portfolio


ARMS, SHARDS = portfolio.ARMS, 8
DRAWS, ENGINEERING = tuple(range(2225000, 2225512)), 2224999
harness = prior.harness


def evaluate_case(design_name, identity):
    return portfolio.compare(import_module(design_name), identity)


def registration(design):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in design.FAMILIES},
                            ARMS=ARMS, matrix=design.matrix, case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(portfolio.cell, design), verdict=partial(portfolio.verdict, design))


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument('--design', required=True)
    operations = options.add_subparsers(dest='operation', required=True)
    generation = operations.add_parser('generate')
    generation.add_argument('--family', required=True)
    generation.add_argument('--law', required=True)
    generation.add_argument('--shard', required=True, type=int)
    generation.add_argument('--output', required=True, type=Path)
    generation.add_argument('--engineering', action='store_true')
    generation.add_argument('--workers', type=int, default=2)
    assembly = operations.add_parser('assemble')
    assembly.add_argument('--source', required=True, type=Path)
    assembly.add_argument('--output', required=True, type=Path)
    values = vars(options.parse_args())
    design = import_module(values.pop('design'))
    operation = values.pop('operation')
    with registration(design):
        handler = harness.generate if operation == 'generate' else harness.assemble
        handler(**values)


if __name__ == '__main__':
    main()
