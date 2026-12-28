import unittest

from wide_transfer.probe_transport_risk import lease_risk, maximum_live_probability


class ProbeTransportRiskTests(unittest.TestCase):
    def test_matching_raw_laws_allow_the_monitored_experiment_schedule(self):
        self.assertEqual(maximum_live_probability(.05, 1., 2), .025)
        self.assertEqual(2 * lease_risk(.025, 1.), .05)

    def test_relative_risk_changes_the_safe_rate_even_with_the_same_probes(self):
        adjusted = maximum_live_probability(.05, 2., 2)
        self.assertAlmostEqual(adjusted, .012658227848101266)
        self.assertAlmostEqual(2 * lease_risk(adjusted, 2.), .05)
        self.assertGreater(2 * lease_risk(.025, 2.), .09)
        self.assertEqual(maximum_live_probability(.05, 0., 2), 1.)
        self.assertEqual(lease_risk(1., 0.), 0.)
