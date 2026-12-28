"""Reproduce the correction report with the registered two-family stage roster."""

from functools import partial
from unittest.mock import patch

from wide_transfer import variable_commitment_payoff_correction as design
from wide_transfer import verify_public_history_reuse_external_report as verification


if __name__ == '__main__':
    registration = design.lock()
    protected_conditions = sum(len(design.regimes(family)) for family in design.NOMINATIONS)
    observations = partial(verification.stage.observations, conditions=protected_conditions)
    with (patch.object(design, 'lock', lambda: registration),
          patch.object(verification, 'design', design),
          patch.object(verification.stage, 'observations', observations)):
        verification.main()
