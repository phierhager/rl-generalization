"""Run the frozen readout portfolio on subsequently selected families."""

from importlib import import_module
from unittest.mock import patch

from wide_transfer import persistent_event_external_study as runner
from wide_transfer.timed_readout_external_evaluation import ARMS, validate, verdict


NAMESPACE = 'external-timed-readout-portfolio'
DRAWS, ENGINEERING = tuple(range(1255000, 1256024)), 1256999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8


def evaluate(identity, registration):
    design = import_module(registration)
    row = design.PANEL.case(*identity)
    validate(design.PANEL, row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, verdict=verdict, evaluate=evaluate)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()
