"""Run the repeated-readout learner on families selected after its hosted seal."""

from importlib import import_module
from unittest.mock import patch

from wide_transfer import persistent_event_external_study as runner
from wide_transfer.repeated_readout_external_evaluation import ARMS, validate, verdict


NAMESPACE = 'external-repeated-readout-evidence'
DRAWS, ENGINEERING = tuple(range(1275000, 1276024)), 1276999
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
