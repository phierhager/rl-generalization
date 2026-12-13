"""Measure transfer of checked history programs against the previous learner."""

from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

from wide_transfer import adaptive_history_external_study as predecessor
from wide_transfer import adaptive_history_planning as baseline
from wide_transfer import live_transition_credit_study as cli
from wide_transfer import structured_history_portfolio as learner


NAMESPACE = 'external-structured-history'
DRAWS, ENGINEERING = tuple(range(2013800, 2014312)), 2014399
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
