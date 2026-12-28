"""Authenticate and replay the external evidence-priority qualification."""

from unittest.mock import patch

from wide_transfer import verify_public_history_reuse_external_report as verification
from wide_transfer.verify_variable_history_external_report import recover


SIGNED_REPLAY = verification.replay


def replay(item):
    from wide_transfer import evidence_priority_transfer_external as design

    with patch.object(verification, 'design', design):
        return SIGNED_REPLAY(item)


if __name__ == '__main__':
    from wide_transfer import evidence_priority_transfer_external as design

    with patch.multiple(verification, design=design, replay=replay, recover=recover):
        verification.main()
