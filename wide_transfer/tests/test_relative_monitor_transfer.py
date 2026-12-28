import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_panel import Family
from wide_transfer.relative_monitor_evaluation import EARLY_DELAY, Evaluation, verdict
from wide_transfer.relative_monitor_study import validate
from wide_transfer.relative_monitor_transfer import ARMS, PAIR_BLOCK, AdvantageWatch
from wide_transfer.tests.test_localized_repair_transfer import ThreeChanges


class AdvancingReference(ThreeChanges):
    def step(self, action):
        if action == 2 and self.age in (0, 3, 7):
            self.changed.add(self.age)
        self.spent += 1
        self.age += 1
        done = self.age == 10 or action == 0
        if done:
            if action == 0:
                self.raw = .25
            elif self.law == "objective" and self.spent >= self.edit:
                self.raw = .82 if self.changed else 1.
            else:
                self.raw = .5 + .10 * len(self.changed)
        return action, Outcome(0, self.raw if done else 0., 0, done)


class RelativeMonitorTests(unittest.TestCase):
    def test_safe_withdrawal_counts_as_protection_without_exposure(self):
        cells = [dict(qualified=True, family=family, regime="objective", arm=ARMS[1], phase=phase,
                      paired_lower=.12, risk_upper=.04, paid_upper=.04, role_averaged_operational_harm_upper=.01,
                      risk_pass=False, oracle_80=False, oracle_90=False, prompt_lower=.23)
                 for family in ("first", "second") for phase in ("sampled", "final")]
        cells.extend([dict(qualified=False, control_pass=True)] * 2)
        outcome = verdict(cells)
        self.assertTrue(outcome["component_pass"])
        self.assertEqual(outcome["protective_gain_families"], 2)
        self.assertEqual(outcome["joint_80"], 0)

    def test_the_same_candidate_reading_has_opposite_implications(self):
        safe, lost = AdvantageWatch(), AdvantageWatch()
        self.assertFalse(any(safe.add(.82, .65) for _ in range(PAIR_BLOCK)))
        results = [lost.add(.82, 1.) for _ in range(PAIR_BLOCK)]
        self.assertFalse(any(results[:-1]))
        self.assertTrue(results[-1])

    def test_withdrawal_after_a_nondecreasing_absolute_return(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        panel = Evaluation("relative-watch-fixture", {"fixture": Family(16), "control": Family(16, qualified=False)},
                           lambda f: ("stationary", "objective") if f == "fixture" else ("unspecified", "misdeclared"),
                           AdvancingReference, lambda _: reference, lambda *_: reference,
                           lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        edited = panel.case("fixture", "objective", 508)
        ordinary = panel.case("fixture", "stationary", 508)
        validate(panel, edited, ("fixture", "objective", 508))
        validate(panel, ordinary, ("fixture", "stationary", 508))
        a, b = (edited["arms"][arm] for arm in ARMS)
        self.assertEqual(a["initial"], b["initial"])
        self.assertTrue(edited["nonfalling_reversal"])
        self.assertFalse(a["alarms"])
        self.assertEqual(b["alarms"][0]["cause"], "relative")
        self.assertLessEqual(b["alarms"][0]["time"] - edited["switch"], EARLY_DELAY)
        self.assertAlmostEqual(a["scores"]["final"]["value"], .82)
        self.assertAlmostEqual(b["scores"]["final"]["value"], 1.)
        self.assertFalse(b["repair"]["approved"])
        self.assertTrue(all(not arm["alarms"] for arm in ordinary["arms"].values()))
