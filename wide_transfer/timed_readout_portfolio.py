"""Try authenticated readout discovery when the archived cyclic policy has no phase fit."""

from functools import partial
from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import combined_evidence_feedback as combined
from wide_transfer.cyclic_archive_feedback import CycleReplay


PASSIVE_FALLBACK = combined.acquisition.build
CHARGES = 'global_charge', 'fit_charge', 'scope_charge'


def propose(world, reference, capability, deadline, seed, floor, score):
    policy, status, readout_fit = readout.build(world, reference, capability, deadline, seed, floor, score, timing=True)
    if policy or status != 'complete':
        return policy, status, dict(readout_fit, readout_fallback=False)
    options, status, fallback = PASSIVE_FALLBACK(world, reference, capability, deadline, seed, floor, score)
    charges = {key: fallback[key]+readout_fit[key] for key in CHARGES}
    evidence = {key: value for key, value in readout_fit.items() if key.startswith('readout_')}
    return options, status, dict(fallback, **evidence, **charges, start=readout_fit['start'], readout_fallback=True)


class Portfolio(CycleReplay):
    def compare(self, world, reference, capability, deadline, seed, floor, score, *, timed):
        build = partial(super().build, reuse=True)
        if not timed:
            return build(world, reference, capability, deadline, seed, floor, score)
        with patch.object(combined.acquisition, 'build', propose):
            return build(world, reference, capability, deadline, seed, floor, score)
