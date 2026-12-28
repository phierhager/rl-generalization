import unittest

from wide_transfer.study import exposures, ticket_at, upper_binomial


class PanelTests(unittest.TestCase):
    def test_change_crosses_a_live_lease_and_an_episode(self):
        tickets = [dict(policy="old", start=10, end=50), dict(policy="new", start=60, end=80)]
        self.assertEqual(ticket_at(tickets, 60), "new")
        self.assertIsNone(ticket_at(tickets, 50))
        self.assertEqual(exposures(tickets, "old", "actions", 25, 70, 20),
                         {("old", "stationary", 0), ("old", "actions", 0), ("old", "actions", 5),
                          ("new", "actions", 0)})
        self.assertEqual(exposures(tickets, None, "actions", 50, 59, 49), {("old", "stationary", 0)})

    def test_absence_of_certification_has_no_conditional_risk_estimate(self):
        self.assertIsNone(upper_binomial(0, 0, 0.0005))
        self.assertGreater(upper_binomial(0, 148, 0.0005), 0.05)
        self.assertLessEqual(upper_binomial(0, 149, 0.0005), 0.05)


if __name__ == "__main__":
    unittest.main()
