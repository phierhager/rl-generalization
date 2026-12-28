from math import ceil, log, log1p
from statistics import mean
import unittest

from scipy.stats import binom

from wide_transfer.audit_checkpoint_power import assessment_power, conditional_gate_power, zero_loss_requirement


class AuditCheckpointPowerTests(unittest.TestCase):
    def test_nested_exposure_counts_bound_the_original_checkpoint(self):
        internal = zero_loss_requirement(.0025, .05)
        external = zero_loss_requirement(.02 / 180, .05)
        self.assertEqual((internal, external), (117, 178))
        release = mean(float(binom.sf(internal - 1, n, .5)) for n in range(128, 384))
        self.assertAlmostEqual(release, .5859375, places=11)
        self.assertLess(assessment_power(256, external, release), .0002)

    def test_full_exposure_uses_the_registered_ratio_bound(self):
        n, tail = 300, .0025
        ratio_adjusted_limit = .05 * tail ** (1 / n)
        required = ceil(log(tail) / log1p(-ratio_adjusted_limit))
        self.assertAlmostEqual(conditional_gate_power(n, 1., tail, .05), binom.sf(required - 1, n, .5))
        self.assertEqual(conditional_gate_power(n, 0., tail, .05), 0.)
