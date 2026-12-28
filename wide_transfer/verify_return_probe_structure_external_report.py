"""Authenticate and independently replay the registered external structure portfolio."""

from unittest.mock import patch

from wide_transfer import verify_public_history_reuse_external_report as verification
from wide_transfer.verify_variable_history_external_report import recover


SIGNED_REPLAY = verification.replay


def replay(item):
    from wide_transfer import return_probe_structure_external as design

    with patch.object(verification, 'design', design):
        return SIGNED_REPLAY(item)


def main():
    from wide_transfer import return_probe_structure_external as design

    with patch.multiple(verification, design=design, replay=replay, recover=recover):
        verification.main()


if __name__ == '__main__':
    main()
