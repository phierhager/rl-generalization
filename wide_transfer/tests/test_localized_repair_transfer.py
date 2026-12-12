import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_panel import Family
from wide_transfer.localized_repair_evaluation import Evaluation
from wide_transfer.localized_repair_study import validate
from wide_transfer.tests.test_compose_decisions_transfer import CoupledChoices


class ThreeChanges(CoupledChoices):
    def __init__(self, family, regime, switch, seed):
        super().__init__(family, regime, switch, seed)
        self.edit = switch
        self.law = regime

    def reset(self):
        super().reset()
        self.changed = set()
        return 0

    def step(self, action):
        if action == 2 and self.age in (0, 3, 7):
            self.changed.add(self.age)
        self.spent += 1
        self.age += 1
        done = self.age == 10 or action == 0
        edited = self.spent >= self.edit
        hazard = edited and ((self.law == "dynamics" and len(self.changed) == 3)
                             or (self.law == "actions" and {0, 3} <= self.changed))
        if done:
            self.raw = .25 if action == 0 else 0. if hazard else .5 + .15 * len(self.changed)
        return action, Outcome(0, max(.25, self.raw) if done else 0., 0, done)


class LocalizedRepairTests(unittest.TestCase):
    def test_localized_repair_retains_two_choices_and_falls_back_if_they_still_fail(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        panel = Evaluation("localize-fixture", {"fixture": Family(16), "control": Family(16, qualified=False)},
                           lambda f: ("dynamics", "actions") if f == "fixture" else ("unspecified", "misdeclared"),
                           ThreeChanges, lambda _: reference, lambda *_: reference,
                           lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        retained = panel.case("fixture", "dynamics", 508)
        still_harmful = panel.case("fixture", "actions", 508)
        for row in (retained, still_harmful):
            validate(panel, row, ("fixture", row["regime"], 508))
            original, localized = (row["arms"][name] for name in ("single_repair", "localized_repair"))
            self.assertEqual(original["alarms"][0], localized["alarms"][0])
            self.assertEqual(localized["repair"]["dropped"], 7)
            self.assertTrue(localized["repair"]["approved"])
            self.assertFalse(localized["paid"])
        good = retained["arms"]["localized_repair"]
        self.assertEqual(len(good["repair"]["proposed"]), 2)
        self.assertAlmostEqual(good["scores"]["final"]["value"], .8)
        other = still_harmful["arms"]["localized_repair"]
        self.assertEqual(other["repair"]["stress_returns"], (0.,))
        self.assertEqual(other["repair"]["proposed"], other["single"])
        self.assertAlmostEqual(other["scores"]["final"]["value"], .65)
        for law in panel.regimes("control"):
            validate(panel, panel.case("control", law, 508), ("control", law, 508))
