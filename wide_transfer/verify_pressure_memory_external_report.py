"""Verify every hosted shard, rebuild its report, and replay protected histories."""

from unittest.mock import patch

from wide_transfer import verify_public_history_reuse_external_report as verification
from wide_transfer.verify_variable_history_external_report import recover


SIGNED_REPLAY = verification.replay


def replay(item):
    from wide_transfer import pressure_memory_transfer_external as design

    with patch.object(verification, 'design', design):
        return SIGNED_REPLAY(item)


def main():
    from wide_transfer import pressure_memory_transfer_external as design

    with patch.multiple(verification, design=design, replay=replay, recover=recover):
        verification.main()


if __name__ == '__main__':
    main()
