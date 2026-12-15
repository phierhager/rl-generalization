"""Authenticate the clock and pressure report and replay its matched histories."""

from unittest.mock import patch

from wide_transfer import clock_pressure_transfer_external as design
from wide_transfer import verify_public_history_reuse_external_report as verification


if __name__ == '__main__':
    with patch.object(verification, 'design', design):
        verification.main()
