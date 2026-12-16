"""Verify the authenticated held-out return-learning report with independent replays."""

from unittest.mock import patch

from wide_transfer import repeated_history_transfer_external as design
from wide_transfer import verify_public_history_reuse_external_report as report


if __name__ == '__main__':
    with patch.object(report, 'design', design):
        report.main()
