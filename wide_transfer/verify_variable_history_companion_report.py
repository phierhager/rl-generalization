"""Authenticate the native companion with the same paired-source checks."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import variable_history_native_companion as design
from wide_transfer import verify_public_history_reuse_external_report as verification
from wide_transfer.verify_variable_history_external_report import recover


SIGNED_REPLAY = verification.replay


def replay(item):
    with patch.object(verification, 'design', design):
        return SIGNED_REPLAY(item)


def main():
    stages = SimpleNamespace(observations=partial(verification.stage.observations, conditions=7))
    with patch.multiple(verification, design=design, replay=replay, recover=recover, stage=stages):
        verification.main()


if __name__ == '__main__':
    main()
