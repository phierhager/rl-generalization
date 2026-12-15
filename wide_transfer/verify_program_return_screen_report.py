"""Authenticate the live screening study and replay its registered and adverse histories."""

from unittest.mock import patch

from wide_transfer import program_return_screen_study as design
from wide_transfer import verify_public_history_reuse_external_report as verification
from wide_transfer.verify_variable_history_external_report import recover


SIGNED_REPLAY = verification.replay


def replay(item):
    with patch.object(verification, 'design', design):
        return SIGNED_REPLAY(item)


if __name__ == '__main__':
    with patch.multiple(verification, design=design, replay=replay, recover=recover):
        verification.main()
