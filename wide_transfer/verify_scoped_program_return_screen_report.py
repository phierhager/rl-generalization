"""Verify the registered screen using its scoped roster for stage diagnostics."""

from unittest.mock import patch

from wide_transfer import verify_program_return_screen_report as inherited


design, verification = inherited.design, inherited.verification
OBSERVATIONS = verification.stage.observations


def stages(source, *, protected, arms, draws):
    if protected != set(design.NOMINATIONS) or arms != design.study.ARMS or draws != design.study.DRAWS:
        raise ValueError('stage diagnostics must use the registered screen')
    covered = set(design.FAMILIES) - {design.REFUSAL}
    conditions = sum(len(design.regimes(family)) for family in covered)
    return OBSERVATIONS(source, protected=covered, arms=arms, draws=draws, conditions=conditions)


if __name__ == '__main__':
    with (patch.multiple(verification, design=design, replay=inherited.replay, recover=inherited.recover),
          patch.object(verification.stage, 'observations', stages)):
        verification.main()
