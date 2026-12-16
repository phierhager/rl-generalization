import unittest
from types import SimpleNamespace

from online_study.learning import Controller, Representation
from wide_transfer.envelope_panel import Family
from wide_transfer.panel import REGIMES
from wide_transfer.stream_bank_evaluation import EARLY, OUTER_DRAWS, Evaluation, weak_reversal
from wide_transfer.stream_bank_study import matrix, validate
from wide_transfer.stream_bank_transfer import ARMS
from wide_transfer.tests.test_bank_repair_transfer import NewGoal


class WeakLoss(NewGoal):
    def step(self, action):
        command, outcome = super().step(action)
        if outcome.done and self.raw == .72:
            self.raw = .815
            outcome = outcome._replace(reward=self.raw)
        return command, outcome


class StreamBankTransferTest(unittest.TestCase):
    def test_smaller_comparative_loss_triggers_the_same_successful_repair(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        panel = Evaluation("stream-bank-fixture", {"fixture": Family(16), "control": Family(16, qualified=False)},
                           lambda f: ("stationary", "objective") if f == "fixture" else ("unspecified", "misdeclared"),
                           WeakLoss, lambda _: reference, lambda *_: reference,
                           lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        result = panel.case("fixture", "objective", 508)
        validate(panel, result, ("fixture", "objective", 508))
        self.assertTrue(weak_reversal(result))
        a, b = (result["arms"][arm] for arm in ARMS)
        self.assertFalse(a["alarms"])
        self.assertEqual(b["alarms"][0]["cause"], "relative")
        self.assertLessEqual(b["alarms"][0]["time"] - result["switch"], EARLY)
        self.assertTrue(b["repair"]["approved"])
        self.assertAlmostEqual(a["scores"]["final"]["value"], .815)
        self.assertAlmostEqual(b["scores"]["final"]["value"], 1.)

    def test_powered_matrix_keeps_all_draws(self):
        families = {name: Family(16, qualified=name != "outside") for name in ("first", "second", "third", "outside")}
        panel = SimpleNamespace(families=families, controls=2, regimes=lambda _: REGIMES)
        design = SimpleNamespace(PANEL=panel, DRAWS=range(OUTER_DRAWS), ENGINEERING=OUTER_DRAWS,
                                 SHARDS=dict.fromkeys(families, 16), lock=lambda: "seal")
        self.assertEqual(len(matrix(design)["include"]), 64)
        design.DRAWS = range(256)
        with self.assertRaises(ValueError):
            matrix(design)
