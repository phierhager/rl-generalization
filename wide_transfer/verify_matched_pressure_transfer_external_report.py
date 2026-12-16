"""Authenticate the held-out probe-matched pressure report and independent histories."""

from unittest.mock import patch

from wide_transfer import matched_pressure_transfer_external as design
from wide_transfer import verify_public_history_reuse_external_report as report


if __name__ == '__main__':
    with patch.object(report, 'design', design):
        report.main()
