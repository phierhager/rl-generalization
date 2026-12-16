"""Authenticate the external response trials and replay boundary and loss histories."""

from unittest.mock import patch

from wide_transfer import adaptive_evidence_transfer_external as design
from wide_transfer import verify_adaptive_terminal_evidence as authentication
from wide_transfer import verify_public_history_reuse_external_report as report


if __name__ == '__main__':
    with patch.multiple(report, design=design, recover=authentication.recover):
        report.main()
