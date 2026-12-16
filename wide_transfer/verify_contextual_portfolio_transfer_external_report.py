"""Authenticate the external contextual-portfolio report and replay its scientific histories."""

from unittest.mock import patch

from wide_transfer import contextual_portfolio_transfer_external as design
from wide_transfer import verify_public_history_reuse_external_report as verification


if __name__ == '__main__':
    with patch.object(verification, 'design', design):
        verification.main()
