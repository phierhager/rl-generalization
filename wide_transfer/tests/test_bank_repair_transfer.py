import unittest
from dataclasses import replace

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.bank_repair_evaluation import Evaluation
from wide_transfer.bank_repair_study import validate
from wide_transfer.bank_repair_transfer import ARMS
from wide_transfer.envelope_panel import Family
from wide_transfer.repair_bank import MAX_SCREEN
from wide_transfer.tests.test_localized_repair_transfer import ThreeChanges
from wide_transfer.triggered_audit_transfer import CLOCK


class NewGoal(ThreeChanges):
    def __init__(self, family, regime, switch, seed):
        super().__init__(family, regime, switch, seed)
        self.interface = replace(self.interface, protected=(0, 1, 2, 3), deployment=(0, 1, 2, 3))

    def reset(self):
        observation = super().reset()
        self.alternate = False
        return observation

    def step(self, action):
        if action == 2 and self.age in (0, 3, 7):
            self.changed.add(self.age)
        self.alternate |= action == 3
        self.spent += 1
        self.age += 1
        done = self.age == 10 or action == 0
        if done:
            if action == 0:
                self.raw = .25
            elif self.law == "objective" and self.spent >= self.edit:
                self.raw = 1. if self.alternate else .72 if self.changed else .88
            else:
                self.raw = .40 if self.alternate else .45 + .075 * len(self.changed)
        return action, Outcome(0, self.raw if done else 0., 0, done)


class NoBetterOption(NewGoal):
    def step(self, action):
        command, outcome = super().step(action)
        if outcome.done and self.raw == 1.:
            self.raw = .77
            outcome = outcome._replace(reward=self.raw)
        return command, outcome


class BankRepairTests(unittest.TestCase):
    def panel(self, task):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        return Evaluation("bank-after-reversal-fixture", {"fixture": Family(16), "control": Family(16, qualified=False)},
                          lambda f: ("stationary", "objective") if f == "fixture" else ("unspecified", "misdeclared"),
                          task, lambda _: reference, lambda *_: reference,
                          lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)

    def test_retests_an_old_rejected_command_and_certifies_the_new_gain(self):
        panel = self.panel(NewGoal)
        result = panel.case("fixture", "objective", 508)
        validate(panel, result, ("fixture", "objective", 508))
        a, b = (result["arms"][arm] for arm in ARMS)
        self.assertEqual(a["initial"], b["initial"])
        self.assertEqual(a["alarms"][0], b["alarms"][0])
        self.assertEqual(b["alarms"][0]["cause"], "relative")
        self.assertFalse(a["repair"]["approved"])
        self.assertTrue(b["repair"]["approved"])
        self.assertTrue(any(command == 3 for _, command, _ in b["repair"]["proposed"]))
        screening = b["repair"]["selection"]["episodes"]
        self.assertTrue(0 < screening <= MAX_SCREEN)
        self.assertGreaterEqual(CLOCK[1] - screening, 310)
        self.assertAlmostEqual(a["scores"]["final"]["value"], .88)
        self.assertAlmostEqual(b["scores"]["final"]["value"], 1.)

    def test_retreats_when_fresh_trials_find_no_better_option(self):
        panel = self.panel(NoBetterOption)
        result = panel.case("fixture", "objective", 508)
        validate(panel, result, ("fixture", "objective", 508))
        repair = result["arms"][ARMS[1]]["repair"]
        self.assertEqual(repair["selection"]["viable"], 0)
        self.assertIsNone(repair["proposed"])
        self.assertFalse(repair["approved"])
        self.assertAlmostEqual(result["arms"][ARMS[1]]["scores"]["final"]["value"], .88)
