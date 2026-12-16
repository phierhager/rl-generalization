import json
import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family
from wide_transfer.guarded_evaluation import QUALIFIED_LAWS
from wide_transfer.repair_stress import EXTRA_EPISODES, options, select
from wide_transfer.repair_stress_evaluation import Evaluation
from wide_transfer.repair_stress_study import validate
from wide_transfer.repair_stress_transfer import ARMS, run
from wide_transfer.tests.test_decision_guard import CalendarChange
from wide_transfer.transport_learner import CheckedTrials


class TailFixture:
    def __init__(self):
        self.interface = EnvelopeInterface(14, 0, (0, 1, 2, 3), (0, 1, 2, 3), 0, (), fixed_retreat=.25,
                                           early_exit_floor=.25, terminal_rewards_only=True)
        self.spent = self.blocked = self.challenged_resets = 0
        self.challenge = False

    def set_challenge(self, enabled):
        self.challenge = enabled

    def reset(self):
        self.spent += 1
        self.challenged_resets += self.challenge
        self.age, self.actuations, self.raw = 0, 0, 0.
        return 0

    def step(self, action):
        self.spent += 1
        self.age += 1
        self.actuations += action == 3
        unsafe = self.challenge and self.age == 7 and action == 3 and self.actuations == 2
        done = unsafe or self.age == 13 or action == 0
        if done:
            self.raw = .25 if action == 0 else 0. if unsafe else (.90 if self.actuations == 2 else .85 if self.actuations == 3 else .35)
        return action, Outcome(0, max(.25, self.raw) if done else 0., 0, done)

    def truncate(self):
        pass


class RepairFixture(CalendarChange):
    def __init__(self, change):
        super().__init__(change)
        self.challenge = False
        self.challenged_resets = 0

    def set_challenge(self, enabled):
        self.challenge = enabled

    def reset(self):
        self.challenged_resets += self.challenge
        return super().reset()

    def step(self, action):
        if self.challenge and action == 3:
            self.spent += 1
            self.raw = 0.
            return action, Outcome(0, .25, 0, True)
        return super().step(action)


class RepairStressTest(unittest.TestCase):
    def test_protected_challenges_discriminate_a_fragile_composition(self):
        reference = DeadlineController(Controller(Representation(), 0, {(0,): (1,) * 14}))
        fragile = ((0, 3, ()), (3, 1, ()), (6, 3, ()))
        robust, = options(fragile)[1:]
        for challenged in (False, True):
            native = TailFixture()
            proposal, statistics = select(CheckedTrials(native), reference, fragile, "tail-fixture", .25,
                                          lambda _: native.raw, challenged)
            self.assertEqual(proposal, robust if challenged else fragile)
            self.assertEqual(statistics["episodes"], EXTRA_EPISODES)
            self.assertEqual(statistics["passed"], 1 if challenged else 2)
            self.assertEqual(native.challenged_resets, 24 if challenged else 0)
            self.assertFalse(native.challenge)

    def test_repeated_guard_retains_the_first_alarm_and_refuses_an_unsafe_repair(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})
        results = []
        for arm in ARMS:
            native = RepairFixture(30000)
            result = run(native, reference, "challenge-rollout", .25, arm, lambda _: native.raw)
            self.assertEqual(native.challenged_resets > 0, arm == ARMS[1])
            self.assertFalse(native.challenge)
            self.assertTrue(result["initial_proof"]["approved"])
            self.assertEqual(result["repair"]["approved"], arm == ARMS[0])
            self.assertFalse(result["live_losses"])
            results.append(result)
        self.assertEqual(results[0]["alarms"][0], results[1]["alarms"][0])
        self.assertEqual(results[0]["repair"]["primary"], results[1]["repair"]["primary"])

    def test_validation_preserves_equal_screening_counts(self):
        def make_policy(command):
            actions = (command,) * 3 + (1,) * 10 + (0,)
            return Controller(Representation(), 0, {(0,): actions[::-1]})

        panel = Evaluation("repair-challenge-fixture", {"fixture": Family(14)}, lambda _: QUALIFIED_LAWS,
                           lambda _family, law, time, _seed: RepairFixture(100000 if law == "stationary" else time),
                           lambda _: make_policy(1), lambda _world, law: make_policy(2 if law == "stationary" else 3),
                           lambda _family, _law: .25, lambda world, _: world.raw, lambda _family, _law: 1.)
        identity = "fixture", "dynamics", 1
        row = json.loads(json.dumps(panel.case(*identity)))
        validate(panel, row, identity)
        self.assertEqual(len(panel.aggregate(*identity[:2], [row])), 4)
        row["arms"][ARMS[1]]["repair"]["screen"]["episodes"] += 1
        with self.assertRaisesRegex(ValueError, "episode counts differed"):
            validate(panel, row, identity)
