"""Reproduce every disclosed return-probe qualification result from signed sources."""

from functools import partial
from unittest.mock import patch

from wide_transfer import return_probe_budget_study as design
from wide_transfer import verify_public_history_reuse_external_report as verification


ORIGINAL_REPLAY = verification.replay


def replay(item):
    with patch.object(verification, 'design', design):
        return ORIGINAL_REPLAY(item)


def main():
    observation = partial(verification.stage.observations, conditions=5*7)
    with (patch.multiple(verification, design=design, replay=replay),
          patch.object(verification.stage, 'observations', observation)):
        verification.main()


if __name__ == '__main__':
    main()
