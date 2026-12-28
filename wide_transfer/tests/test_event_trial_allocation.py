import unittest
from types import SimpleNamespace

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_allocation_evaluation import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.event_allocation_study import matrix, roster
from wide_transfer.event_timed_repair import EVENT, compile_program
from wide_transfer.event_trial_allocation import EventLog, allocation, collect
from wide_transfer.repair_admission import RepairWindow
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.shared_event_log import LOGGED_EPISODES, logger_bank
from wide_transfer.tests.test_event_timed_repair import DelayedPayout, Reference
from wide_transfer.transport_learner import CheckedTrials


class EventTrialAllocationTests(unittest.TestCase):
    def setUp(self):
        self.reference = DeadlineController(Reference())
        self.plan = ((0, 1, ()), (10, 2, ()))
        self.horizon = 19

    def test_final_trial_prefers_a_candidate_that_can_reach_three(self):
        matrix = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        self.assertEqual(allocation(matrix, (0, 2, 1), 1), (1, 4, 1))
        self.assertEqual(allocation(matrix, (3, 1, 1), 1), (1, 1, 1))

    def test_credits_include_all_labels_with_the_same_executed_path(self):
        markers = (('enter', 2), ('leave', 1), ('enter', 3))
        policies = tuple(compile_program(self.reference, (self.plan, (EVENT, 1, 14, *marker)), self.horizon)
                         for marker in markers)
        shared, unique = (1, 2, 1, 1), (1, 3, 2, 1)
        evidence = EventLog(policies, [shared, unique], self.horizon, 1)
        evidence.add(0, (4, 1, 1), shared, .8)
        evidence.add(0, (4, 1, 1), unique, .4)
        estimates = evidence.estimates()
        self.assertEqual(estimates['exposures'], (2, 1, 0))
        self.assertAlmostEqual(estimates['means'][0], (1.2 * .8 + 1.5 * .4) / (1.2 + 1.5))
        self.assertAlmostEqual(estimates['means'][1], .8)

    def test_complete_screen_replays_choices_with_the_same_trial_cap(self):
        meter = RepairWindow(CheckedTrials(DelayedPayout()), self.horizon + 1)
        seed = 'allocation-development'
        result = collect(meter, self.reference, (self.plan, None), seed, .25, lambda trial: trial.returned)
        self.assertEqual(len(result['log']), LOGGED_EPISODES)
        paths = result['paths']
        _, policies = logger_bank(self.reference, self.plan, self.horizon, paths, result['window'])
        replay = EventLog(policies, paths, self.horizon, seed)
        self.assertEqual(replay.replay(result['log']), result['estimates'])
        self.assertLessEqual(result['interactions'], 36 * (self.horizon + 1))
        assigned, weights, path, value = result['log'][0]
        forged = [(assigned, (weights[0] + 1, *weights[1:]), path, value), *result['log'][1:]]
        with self.assertRaisesRegex(ValueError, 'frozen event allocation'):
            EventLog(policies, paths, self.horizon, seed).replay(forged)

    def test_registered_2048_draws_partition_into_unequal_shards(self):
        families = {name: SimpleNamespace(qualified=(name != 'refused')) for name in ('a', 'b', 'c', 'refused')}
        shards = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in families.items()}

        def regimes(name):
            return ('absent', 'misdeclared') if name == 'refused' else LAWS

        panel = SimpleNamespace(families=families, regimes=regimes, controls=2)
        design = SimpleNamespace(PANEL=panel, SHARDS=shards, DRAWS=DRAWS, ENGINEERING=ENGINEERING,
                                 lock=lambda: 'fixture', regimes=regimes)
        jobs = matrix(design)['include']
        self.assertEqual(len(jobs), 152)
        draws = [draw for job in jobs if job['family'] == 'a'
                 for _, law, draw in roster(design, 'a', job['shard']) if law == 'dynamics']
        self.assertEqual(sorted(draws), list(DRAWS))
        self.assertEqual(len(DRAWS[0::QUALIFICATION_SHARDS]), 43)
        self.assertEqual(len(DRAWS[QUALIFICATION_SHARDS - 1::QUALIFICATION_SHARDS]), 42)
