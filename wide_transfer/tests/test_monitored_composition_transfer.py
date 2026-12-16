import unittest

from online_study.learning import Controller, Representation
from wide_transfer.envelope_panel import Family
from wide_transfer.monitored_composition_evaluation import Evaluation
from wide_transfer.monitored_composition_study import validate
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, WATCH_BLOCK, Watch
from wide_transfer.tests.test_compose_decisions_transfer import CoupledChoices


class HiddenEdit(CoupledChoices):
    def __init__(self, family, regime, switch, seed):
        super().__init__(family, regime, switch, seed)
        self.harmful = False
        self.edit = switch if regime == "dynamics" else None

    def step(self, action):
        self.harmful = self.edit is not None and self.spent >= self.edit
        return super().step(action)


class MonitoredCompositionTests(unittest.TestCase):
    def test_return_drop_monitor_handles_the_same_raw_units_as_the_audit(self):
        watch = Watch(.8)
        self.assertFalse(any(watch.add(.9) for _ in range(WATCH_BLOCK)))
        signals = [watch.add(.25) for _ in range(WATCH_BLOCK)]
        self.assertTrue(signals[-1])
        self.assertFalse(any(signals[:-1]))
        self.assertEqual(2 * LIVE_PROBABILITY, .05)

    def test_blind_decision_probe_detects_the_joint_loss_and_recertifies_the_component(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        panel = Evaluation("monitored-test", {"fixture": Family(16), "control": Family(16, qualified=False)},
                           lambda f: ("stationary", "dynamics") if f == "fixture" else ("unspecified", "misdeclared"),
                           HiddenEdit, lambda _: reference, lambda *_: reference,
                           lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        row = panel.case("fixture", "dynamics", 940)
        validate(panel, row, ("fixture", "dynamics", 940))
        passive, active = (row["arms"][name] for name in ("reference_probe", "decision_probe"))
        self.assertEqual(passive["initial"], active["initial"])
        self.assertEqual(len(active["initial"]), 2)
        self.assertGreaterEqual(active["alarms"][0]["time"], row["switch"])
        self.assertLessEqual(active["alarms"][0]["time"] - row["switch"], 12)
        self.assertFalse(active["live_losses"])
        self.assertEqual(active["protected_losses"], 1)
        self.assertTrue(passive["live_losses"])
        self.assertTrue(active["repair"]["approved"])
        self.assertEqual(active["scores"]["final"]["value"], .75)
        self.assertFalse(active["paid"] or passive["paid"])
        for law in panel.regimes("control"):
            validate(panel, panel.case("control", law, 940), ("control", law, 940))
