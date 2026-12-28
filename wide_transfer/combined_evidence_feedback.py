"""Use validated cyclic state or feedback based on acquired observations."""

from unittest.mock import patch

from wide_transfer import observable_cycle_feedback as cycles
from wide_transfer import retry_acquisition_feedback as acquisition


def build(world, reference, capability, deadline, seed, floor, score):
    with patch.object(cycles.fallback_builder, 'focused', acquisition.build):
        return cycles.fit(world, reference, capability, deadline, seed, floor, score, observe=True)
