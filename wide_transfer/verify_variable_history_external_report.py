"""Apply the authenticated public-history report checks to its frozen successor."""

from unittest.mock import patch

from wide_transfer import verify_public_history_reuse_external_report as verification


SIGNED_REPLAY = verification.replay


def replay(item):
    from wide_transfer import variable_history_transfer_external as design

    with patch.object(verification, 'design', design):
        return SIGNED_REPLAY(item)


def main():
    from wide_transfer import variable_history_transfer_external as design

    with patch.multiple(verification, design=design, replay=replay):
        verification.main()


if __name__ == '__main__':
    main()
