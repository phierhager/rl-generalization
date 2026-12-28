import json
import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import Family
from wide_transfer.guarded_evaluation import QUALIFIED_LAWS
from wide_transfer.repair_challenge_validation import calibrate
from wide_transfer.repair_validation_evaluation import Evaluation
from wide_transfer.repair_validation_study import validate
from wide_transfer.repair_validation_transfer import ARMS, run
from wide_transfer.tests.test_decision_guard import CalendarChange
from wide_transfer.tests.test_repair_stress import TailFixture
from wide_transfer.transport_learner import CheckedTrials


class ChallengeFixture(CalendarChange):
    def __init__(self, change, decoy):
        super().__init__(change)
        self.decoy = decoy
        self.challenge = False

    def set_challenge(self, enabled):
        self.challenge = enabled and not self.decoy

    def reset(self):
        self.new_commands = 0
        return super().reset()

    def step(self, action):
        self.new_commands += action == 3
        if self.challenge and self.age == 6 and action == 3 and self.new_commands == 2:
            self.spent += 1
            self.raw = 0.
            return action, Outcome(0, .25, 0, True)
        return super().step(action)


class RepairValidationTest(unittest.TestCase):
    def test_search_finds_an_informative_control_then_confirms_it(self):
        reference = DeadlineController(Controller(Representation(), 0, {(0,): (1,) * 14}))
        environment = TailFixture()
        evidence = {(age, action): (True,) for age in (0, 3, 6) for action in (1, 2, 3)}
        result = calibrate(CheckedTrials(environment), reference, evidence, "probe-evidence", .25, lambda _: environment.raw)
        self.assertTrue(result["supported"])
        self.assertEqual(result["control"], ((0, 3, ()), (6, 3, ())))
        self.assertEqual(result["episodes"], 112)
        self.assertEqual(result["result"]["challenge_only"], 32)
        self.assertFalse(environment.challenge)

    def test_a_decoy_blocks_release_and_keeps_the_same_protected_evidence(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})
        for decoy in (False, True):
            results = []
            for arm in ARMS:
                native = ChallengeFixture(30000, decoy)
                outcome = run(native, reference, "challenge-calibration", .25, arm, lambda _: native.raw)
                self.assertTrue(outcome["initial_proof"]["approved"])
                self.assertEqual(outcome["repair"]["assay"]["supported"], not decoy)
                self.assertEqual(outcome["repair"]["approved"], arm == ARMS[0] or not decoy)
                self.assertFalse(native.challenge)
                results.append(outcome)
            self.assertEqual(results[0]["repair"]["assay"], results[1]["repair"]["assay"])
            self.assertEqual(results[0]["repair"]["screen"], results[1]["repair"]["screen"])

    def test_replay_verifier_rejects_release_on_an_ineffective_challenge(self):
        def policy(command):
            script = (command,) * 3 + (1,) * 10 + (0,)
            return Controller(Representation(), 0, {(0,): script[::-1]})

        panel = Evaluation("challenge-validation-fixture", {"fixture": Family(14)}, lambda _: QUALIFIED_LAWS,
                           lambda _family, _law, time, _seed: ChallengeFixture(time, True),
                           lambda _: policy(1), lambda _world, _law: policy(3), lambda _family, _law: .25,
                           lambda world, _: world.raw, lambda _family, _law: 1.)
        fact = "fixture", "aliased", 8
        row = json.loads(json.dumps(panel.case(*fact)))
        validate(panel, row, fact)
        self.assertEqual(len(panel.aggregate(*fact[:2], [row])), 4)
        repair = row["arms"][ARMS[1]]["repair"]
        repair["candidate"] = repair["screened"]
        with self.assertRaisesRegex(ValueError, "did not follow"):
            validate(panel, row, fact)
