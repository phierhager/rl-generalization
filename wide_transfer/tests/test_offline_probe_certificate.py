import unittest

from wide_transfer.offline_probe_certificate import ProbeCertificate
from wide_transfer.offline_protected_query_design import WORLDS


class ProbeCertificateTests(unittest.TestCase):
    def test_matching_feedback_preserves_the_actual_law(self):
        learner = ProbeCertificate(2,horizon=2)
        commands, offset, toggle = true = WORLDS[0]
        while learner.remaining and learner.certificate() is None:
            learner.begin()
            register = errors = 0
            for parity in (0,1):
                action = learner.action(parity)
                errors += action != commands[parity ^ register ^ offset]
                register ^= action==toggle
                learner.record(parity,action)
            self.assertTrue(learner.finish(0 if errors>1 else 2-errors))
            self.assertTrue(learner.worlds & 1)
        if learner.certificate() is not None:
            self.assertEqual(learner.certificate(),true)

    def test_incompatible_feedback_abstains_using_delivered_actions(self):
        learner = ProbeCertificate(1,horizon=2)
        learner.begin()
        learner.record(0,3)
        with self.assertRaises(ValueError):
            learner.finish(2)
        learner.record(1,3)
        self.assertFalse(learner.finish(2))
        self.assertIsNone(learner.certificate())


if __name__ == '__main__':
    unittest.main()
