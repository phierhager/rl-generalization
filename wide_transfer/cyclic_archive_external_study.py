"""Run the frozen phase-repair comparison on subsequently registered tasks."""

from importlib import import_module
from unittest.mock import patch

from wide_transfer import persistent_event_external_study as runner
from wide_transfer.cyclic_archive_external_evaluation import ARMS, validate, verdict


NAMESPACE = 'external-cyclic-archive-repair'
DRAWS, ENGINEERING = tuple(range(1245000, 1246024)), 1246999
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
