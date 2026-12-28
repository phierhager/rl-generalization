import unittest
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import repair_admission as admission
from wide_transfer.repair_admission_study import check_budget


class CompleteEpisodes:
    def __init__(self, remaining):
        self.interface = SimpleNamespace(horizon=19)
        self.environment = self
        self.spent = admission.TOTAL - remaining
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.spent += self.interface.horizon + 1
        return 1


class RepairAdmissionTests(unittest.TestCase):
    def test_reserve_stops_before_reset_and_increases_only_by_released_audit_trials(self):
        world = CompleteEpisodes((admission.CLOCK[1] + 1) * 20)
        meter = admission.RepairWindow(world, 20)
        self.assertEqual(meter.reset(), 1)
        with self.assertRaises(admission.FitDeadline):
            meter.reset()
        self.assertEqual(world.resets, 1)
        meter.reserve(admission.CLOCK[1] - 2)
        meter.reset()
        meter.reset()
        with self.assertRaises(admission.FitDeadline):
            meter.reset()
        self.assertEqual(world.resets, 3)

    @patch.object(admission, 'conditional_selection')
    def test_fixed_admission_exits_before_protected_fit(self, selected):
        world = CompleteEpisodes((admission.FULL_RESERVE - 1) * 20)
        active, _, _, repair, budget = admission.attempt(world, None, None, {}, (), None, 'test', .2, None,
                                                         'fixed_reserve')
        self.assertIsNone(active)
        self.assertIsNone(repair)
        self.assertEqual(budget, dict(start=world.spent, finish=world.spent, status='admission_refused'))
        selected.assert_not_called()

    @patch.object(admission, 'qualify')
    @patch.object(admission, 'conditional_selection')
    def test_incomplete_metered_fit_never_enters_the_audit(self, selected, qualify):
        world = CompleteEpisodes((admission.CLOCK[1] + 1) * 20)

        def need_two_trials(meter, *_):
            meter.reset()
            meter.reset()

        selected.side_effect = need_two_trials
        active, _, _, repair, budget = admission.attempt(world, None, None, {}, (), None, 'test', .2, None,
                                                         'metered_reserve')
        self.assertIsNone(active)
        self.assertIsNone(repair)
        self.assertEqual(world.resets, 1)
        self.assertEqual(budget['status'], 'fit_exhausted')
        self.assertEqual(budget['finish'], budget['fit_deadline'])
        qualify.assert_not_called()
        check_budget(dict(budget=budget, repair=None, alarms=[dict(time=budget['start'])], spent=world.spent),
                     'metered_reserve', 20)

    @patch.object(admission, 'qualify', return_value=(None, None, {}, None))
    @patch.object(admission, 'select', return_value=(((0, 1, ()),), None))
    @patch.object(admission, 'screen_substitute', return_value=None)
    @patch.object(admission, 'select_recourse', return_value=None)
    @patch.object(admission, 'screen_recourse', return_value=None)
    @patch.object(admission, 'collect', return_value=dict(available=(), global_assay=None))
    @patch.object(admission, 'conditional_selection', return_value=(None, dict(episodes=12), {}))
    def test_delayed_fit_uses_the_frozen_audit_episode_count(self, selected, collected, recourse, prior, substitute,
                                                           proposal, qualify):
        world = CompleteEpisodes((admission.FULL_RESERVE - 4) * 20)
        _, _, _, repair, budget = admission.attempt(world, None, None, {}, (), None, 'test', .2, None,
                                                    'metered_reserve')
        self.assertEqual(budget['status'], 'complete')
        self.assertEqual(budget['audit_episodes'], admission.CLOCK[1] - 12)
        self.assertEqual(qualify.call_args.args[4:7], (admission.CLOCK[1] - 12, 'repair:test', .2))
        check_budget(dict(budget=budget, repair=repair, alarms=[dict(time=budget['start'])], spent=world.spent),
                     'metered_reserve', 20)
