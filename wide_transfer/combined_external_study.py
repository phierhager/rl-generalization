"""Run the combined public-evidence comparison at its frozen cohort and timing."""

from importlib import import_module
from unittest.mock import patch

from wide_transfer import persistent_event_external_study as runner
from wide_transfer.combined_external_evaluation import ARMS, validate, verdict


NAMESPACE = 'external-combined-public-evidence'
DRAWS, ENGINEERING = tuple(range(1240000, 1241024)), 1241999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8
SETTINGS = dict(NAMESPACE=NAMESPACE, DRAWS=DRAWS, ENGINEERING=ENGINEERING, QUALIFICATION_SHARDS=QUALIFICATION_SHARDS,
                REFUSAL_SHARDS=REFUSAL_SHARDS, ARMS=ARMS, verdict=verdict)


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    validate(panel, row, identity)
    return row


def matrix(registration):
    with patch.multiple(runner, **SETTINGS):
        return runner.matrix(registration)


if __name__ == '__main__':
    with patch.multiple(runner, evaluate=evaluate, **SETTINGS):
        runner.main()
