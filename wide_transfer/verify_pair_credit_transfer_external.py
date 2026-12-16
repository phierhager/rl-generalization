"""Verify signed joint-credit shards and independently replay every loss history."""

from unittest.mock import patch

from wide_transfer import pair_credit_transfer_external as design
from wide_transfer import verify_adaptive_terminal_evidence as authentication
from wide_transfer import verify_public_history_reuse_external_report as report


if __name__ == '__main__':
    with patch.multiple(report, design=design, recover=authentication.recover):
        report.main()
