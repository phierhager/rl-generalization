"""Authenticate the structural reply and delayed-feedback report and matched scientific histories."""

from unittest.mock import patch

from wide_transfer import structural_reply_recovery_external as design
from wide_transfer import verify_public_history_reuse_external_report as verification


if __name__ == '__main__':
    with patch.object(verification, 'design', design):
        verification.main()
