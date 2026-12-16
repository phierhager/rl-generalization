import unittest

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import EVENT, compile_program
from wide_transfer.repair_admission import RepairWindow
from wide_transfer.shared_event_log import LOGGED_EPISODES, assignments, collect, compatibility, estimate
from wide_transfer.tests.test_event_timed_repair import DelayedPayout, Reference
from wide_transfer.transport_learner import CheckedTrials


class SharedEventLogTests(unittest.TestCase):
    def setUp(self):
        self.reference = DeadlineController(Reference())
        self.plan = ((0, 1, ()), (10, 2, ()))
        self.horizon = 19

    def make_policies(self):
        markers = (('enter', 2), ('leave', 1), ('enter', 3))
        return tuple(compile_program(self.reference, (self.plan, (EVENT, 1, 14, *marker)), self.horizon)
                     for marker in markers)

    def test_compatible_rules_must_take_the_same_first_changed_command(self):
        policies = self.make_policies()
        self.assertEqual(compatibility(policies, (1, 2, 1, 1), 0, 19), ((0, 1), True))
        self.assertEqual(compatibility(policies, (1, 3, 2, 1), 0, 19), ((0,), True))
        self.assertEqual(compatibility(policies, (1, 1, 1), 0, 19), ((0, 1, 2), False))

    def test_inverse_probability_accounts_for_multiple_compatible_loggers(self):
        policies = self.make_policies()
        log = [(0, (1, 2, 1, 1), .8), (0, (1, 3, 2, 1), .4)]
        result = estimate(policies, log, 19)
        self.assertAlmostEqual(result['means'][0], (.8 / 2. + .4) / 1.5)
        self.assertEqual(result['means'][1:], (.8, None))
        self.assertEqual(result['exposures'], (2, 1, 0))

    def test_complete_shared_screen_stays_inside_fixed_trial_budget(self):
        world = DelayedPayout()
        meter = RepairWindow(CheckedTrials(world), 20)
        evidence = collect(meter, self.reference, (self.plan, None), 'shared-development', .25,
                           lambda trial: trial.returned)
        self.assertEqual(len(evidence['log']), LOGGED_EPISODES)
        expected = assignments('shared-development', len(evidence['patterns']))
        self.assertEqual(tuple(item[0] for item in evidence['log']), expected)
        self.assertIsNotNone(evidence['winner'])
        self.assertTrue(all(value == .95 for value in evidence['challenged']))
        self.assertLessEqual(evidence['interactions'], 36 * 20)
