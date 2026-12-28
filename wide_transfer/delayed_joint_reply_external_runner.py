"""Freeze the external comparison machinery independently of its evaluation families."""

import argparse
from functools import partial
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import delayed_joint_reply_portfolio as portfolio
from wide_transfer import randomized_motion_live_study as previous


ARMS = portfolio.ARMS
SHARDS, DRAWS, ENGINEERING = 6, tuple(range(2218000, 2218512)), 2217999
NAMESPACE = 'external-delayed-motion-and-joint-replies'
harness = previous.harness


def evaluate_case(design_name, identity):
    design = import_module(design_name)
    return portfolio.compare(design, identity, namespace=NAMESPACE)


def registration(design):
    roster = {family: SimpleNamespace(MEMORY_FAMILY=family) for family in design.FAMILIES}
    trial = SimpleNamespace(FAMILIES=roster, ARMS=ARMS, matrix=design.matrix,
                            case=partial(evaluate_case, design.__name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=design.lock, roster=design.roster,
                          cell=partial(portfolio.cell, design), verdict=partial(portfolio.verdict, design))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', required=True)
    commands = parser.add_subparsers(dest='operation', required=True)
    run = commands.add_parser('generate')
    run.add_argument('--family', required=True)
    run.add_argument('--law', required=True)
    run.add_argument('--shard', type=int, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--workers', type=int, default=2)
    run.add_argument('--engineering', action='store_true')
    report = commands.add_parser('assemble')
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    options = vars(parser.parse_args())
    design = import_module(options.pop('design'))
    command = options.pop('operation')
    with registration(design):
        if command == 'generate':
            harness.generate(**options)
        else:
            harness.assemble(**options)


if __name__ == '__main__':
    main()
