"""Run the sealed readout recovery comparison on independently selected tasks."""

from importlib import import_module
from unittest.mock import patch

from wide_transfer import persistent_event_external_study as runner
from wide_transfer.readout_recovery_external_evaluation import ARMS, validate, verdict


NAMESPACE = 'external-readout-recovery'
DRAWS, ENGINEERING = tuple(range(1265000, 1266024)), 1266999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    validate(panel, row, identity)
    return row


SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, verdict=verdict, evaluate=evaluate)


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, **SETTINGS):
        runner.main()
