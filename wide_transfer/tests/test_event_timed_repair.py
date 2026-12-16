import unittest

from online_study.worlds import Outcome
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.event_timed_guard import event_used, guarded_policy, qualify
from wide_transfer.event_timed_repair import ARMS, EVENT, collect, compile_program, nominate, select
from wide_transfer.repair_admission import RepairWindow
from wide_transfer.transport_learner import CheckedTrials


class Reference:
    fallback = 9
    guards = {}
    table = {}

    def __init__(self):
        self.representation = self

    def start(self, observation):
        return observation

    def advance(self, context, action, observation):
        return observation

    def action(self, context, remaining, abort=False):
        return self.fallback if abort else 0


class DelayedPayout:
    def __init__(self):
        self.interface = EnvelopeInterface(19, 9, (0, 1, 2, 9), (0, 1, 2, 9), 0, (), fixed_retreat=.25,
                                           early_exit_floor=.25, terminal_rewards_only=True)
        self.spent = self.blocked = self.resets = 0

    def reset(self):
        self.spent += 1
        self.resets += 1
        self.age, self.paid = 0, .25
        self.signal = 7 + self.resets % 3
        return 1

    def read(self):
        return 1

    def step(self, action):
        self.spent += 1
        if action == 9:
            return action, Outcome(1, .25, 1, True)
        if self.age == self.signal and action == 2:
            self.paid = .95
        self.age += 1
        complete = self.age == 18
        return action, Outcome(1 + int(self.age == self.signal), self.paid if complete else 0., 1, complete)

    def truncate(self):
        pass

    def set_challenge(self, challenged):
        self.challenged = challenged


class EventTimingTests(unittest.TestCase):
    def setUp(self):
        self.reference = DeadlineController(Reference())
        self.scheduled = ((0, 1, ()), (10, 2, ()))

    def test_first_public_event_moves_only_the_last_intervention(self):
        plan = self.scheduled, (EVENT, 4, 14, 'enter', 2)
        world = DelayedPayout()
        controller = compile_program(self.reference, plan, world.interface.horizon)
        trial = episode(CheckedTrials(world), 20, controller)
        self.assertEqual(trial.returned, .95)
        self.assertEqual([index for index, (_, action, _) in enumerate(trial.trace) if action != 0], [0, world.signal])

    def test_event_never_repeats_an_executed_deviation(self):
        restricted = ((0, 2, ()), (10, 2, ())), (EVENT, 4, 14, 'enter', 2)
        controller = compile_program(self.reference, restricted, 19)
        trial = episode(CheckedTrials(DelayedPayout()), 20, controller)
        self.assertEqual(trial.returned, .25)
        self.assertEqual(sum(action == 2 for _, action, _ in trial.trace), 1)

    def test_nomination_counts_only_one_occurrence_per_episode(self):
        paths = ((1, 1, 2, 1, 2), (1, 1, 1, 2, 2), (1, 2, 2, 2, 2), (1, 3, 1, 3, 1))
        self.assertEqual(nominate(paths, (1, 4), 2), (('leave', 1), ('enter', 2)))

    def test_moving_events_receive_a_fresh_scope_and_exact_policy_audit(self):
        world = DelayedPayout()
        augmented = EvidenceEpisodes(world, world.read)
        plan = self.scheduled, (EVENT, 4, 14, 'enter', 2)
        lease, _, proof, _ = qualify(CheckedTrials(world), augmented, self.reference, plan, 384, 'fresh-event', .25,
                                      lambda trial: trial.returned)
        self.assertTrue(proof['approved'])
        self.assertEqual(proof['scope'], 4)
        controller = guarded_policy(self.reference, lease, world.interface.horizon)
        for _ in range(3):
            trial = episode(CheckedTrials(augmented), world.spent + 20, controller)
            self.assertEqual(trial.returned, .95)
            self.assertTrue(event_used(controller, trial))

    def test_protected_trials_select_the_moving_action_from_public_paths(self):
        world = DelayedPayout()
        window = RepairWindow(CheckedTrials(world), 20)
        scheduled = self.scheduled, None
        evidence = collect(window, self.reference, scheduled, .25, lambda trial: trial.returned)
        self.assertIsNotNone(evidence['winner'])
        self.assertEqual(select(scheduled, evidence, ARMS[0], .25), scheduled)
        program = select(scheduled, evidence, ARMS[1], .25)
        self.assertEqual(program[1][0], EVENT)
        self.assertTrue(all(value == .95 for value in evidence['challenged']))
        self.assertFalse(world.challenged)
