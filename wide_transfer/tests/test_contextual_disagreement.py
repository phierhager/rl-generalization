import unittest

from wide_transfer.contextual_disagreement import select_contextual
from wide_transfer.offline_displacement import DisagreementAudit, select_triggered


class ContextualDisagreementTest(unittest.TestCase):
    def test_contextual_release_certifies_when_global_assignment_cannot(self):
        benign = ([.9] * 1600, [.4] * 1600)
        adverse = ([0.] * 400, [.4] * 400)
        unseen = ([], [.4] * 20)
        trials = 4020
        config = dict(reference_harm_upper=0., harm_below=.25, gain_target=.20, risk_limit=.05, alpha=.05)
        pooled = select_triggered({"candidate": DisagreementAudit(trials, tuple(benign[0] + adverse[0]),
                                                                 tuple(benign[1] + adverse[1] + unseen[1]))}, **config)
        conditioned = select_contextual({"benign": benign, "adverse": adverse, "unseen": unseen}, trials, **config)
        self.assertFalse(pooled.certified)
        self.assertTrue(conditioned.certified)
        self.assertEqual(conditioned.probabilities["benign"], 1.)
        self.assertEqual(conditioned.probabilities["adverse"], 0.)
        self.assertEqual(conditioned.probabilities["unseen"], 0.)
        self.assertGreater(conditioned.gain_lower, .30)
        self.assertGreater(conditioned.displacement_lower, .75)
        self.assertLessEqual(conditioned.episode_harm_upper, .05)
        self.assertLessEqual(conditioned.conditional_harm_upper, .05)

    def test_caps_a_positive_but_risky_conditional_improvement(self):
        audit = {"benign": ([.9] * 4000, [.4] * 4000),
                 "variable": ([.95] * 800 + [0.] * 200, [.4] * 1000)}
        result = select_contextual(audit, 10000, reference_harm_upper=0., harm_below=.25,
                                   gain_target=.20, risk_limit=.05, alpha=.05)
        self.assertTrue(result.certified)
        self.assertEqual(result.probabilities["benign"], 1.)
        self.assertGreater(result.probabilities["variable"], 0.)
        self.assertLess(result.probabilities["variable"], 1.)
        self.assertAlmostEqual(result.conditional_harm_upper, .05)

    def test_does_not_release_a_candidate_without_comparison_outcomes(self):
        result = select_contextual({"missing_branch": ([.9] * 100, [])}, 200, reference_harm_upper=0., harm_below=.25,
                                   gain_target=.05, risk_limit=.05, alpha=.05)
        self.assertFalse(result.certified)
        self.assertEqual(result.probabilities["missing_branch"], 0.)
        self.assertIsNone(result.conditional_harm_upper)

    def test_checks_that_first_disagreement_contexts_partition_episodes(self):
        with self.assertRaisesRegex(ValueError, "at most one first disagreement"):
            select_contextual({"x": ([.8], [.3]), "y": ([.7], [.4])}, 3, reference_harm_upper=0., harm_below=.25,
                              gain_target=.05, risk_limit=.05, alpha=.05)
