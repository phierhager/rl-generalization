"""Authenticate the registered witness diagnostic and its independent replays."""

from unittest.mock import patch

from wide_transfer import matched_pressure_witness_study as design
from wide_transfer import verify_public_history_reuse_external_report as report


if __name__ == '__main__':
    with patch.object(design, 'study', design, create=True), patch.object(report, 'design', design):
        report.main()
