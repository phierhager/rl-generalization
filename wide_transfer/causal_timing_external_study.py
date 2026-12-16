"""Qualify delayed planning and intervention timing on independently selected tasks."""

from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

from wide_transfer import causal_timing_portfolio as learner
from wide_transfer import live_transition_credit_study as cli
from wide_transfer import validated_structure_external_study as predecessor
from wide_transfer import validated_structure_portfolio as baseline


NAMESPACE = 'external-causal-timing'
DRAWS, ENGINEERING = tuple(range(2022400, 2022912)), 2022999
SHARDS, ARMS = predecessor.SHARDS, predecessor.ARMS
PREVIOUS_COMPARISON = predecessor.compare


def compare(panel, identity):
    with patch.multiple(predecessor, baseline=baseline, learner=learner):
        return PREVIOUS_COMPARISON(panel, identity)


def evaluate(identity, registration):
    return compare(import_module(registration).PANEL, identity)


@contextmanager
def registration(design):
    with patch.multiple(predecessor, NAMESPACE=NAMESPACE, DRAWS=DRAWS,
                        ENGINEERING=ENGINEERING, evaluate=evaluate):
        with predecessor.registration(design):
            yield


def matrix(design, shards=SHARDS):
    with patch.object(predecessor, 'NAMESPACE', NAMESPACE):
        return predecessor.matrix(design, shards)


if __name__ == '__main__':
    with patch.multiple(cli, registration=registration, matrix=matrix):
        cli.main()
