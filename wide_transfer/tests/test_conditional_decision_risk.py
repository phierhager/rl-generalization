from itertools import product
import unittest

import numpy as np

from wide_transfer.conditional_decision_risk import maximize_disagreement, risk_margin
from wide_transfer.offline_displacement import DisagreementAudit, select_triggered
from wide_transfer.study import upper_binomial


class ConditionalDecisionRiskTests(unittest.TestCase):
    def test_worst_case_margin_matches_every_corner_of_the_joint_region(self):
        weight = np.array([.6, .4])
        lower, upper, harm = (.29, .51), (.54, .85), (.023, .102)
        best = max(sum(w * p * (q - .05) for w, p, q in zip(weight, probabilities, harm, strict=True))
                   for probabilities in product(*zip(lower, upper, strict=True)))
        self.assertAlmostEqual(weight @ risk_margin(lower, upper, harm, .05), best)

    def test_valid_single_candidate_passes_without_ratio_artifact(self):
        audits = {"proposal": DisagreementAudit(512, (1.,) * 120, (.5,) * 120)}
        original = select_triggered(audits, reference_harm_upper=0., harm_below=.5,
                                    gain_target=.02, risk_limit=.05, alpha=.0125)
        self.assertFalse(original.certified)
        _, bounds = original.bounds
        rate = upper_binomial(0, 120, .0025)
        self.assertLess(rate, .05)
        solution = maximize_disagreement([bounds.gain_lower], [bounds.disagreement_lower],
                                         [bounds.disagreement_upper], [rate], .02, .05)
        np.testing.assert_array_equal(solution, [0., 1.])
        self.assertIsNone(maximize_disagreement([bounds.gain_lower], [bounds.disagreement_lower],
                                                [bounds.disagreement_upper], [.051], .02, .05))

    def test_safe_mixture_uses_one_different_adversarial_exposure_per_component(self):
        solution = maximize_disagreement([.20, .25], [.50, .75], [.65, 1.], [0., .075], .02, .05)
        np.testing.assert_allclose(solution, [0., .50, .50])
