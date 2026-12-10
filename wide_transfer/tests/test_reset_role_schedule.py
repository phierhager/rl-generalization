import unittest
from types import SimpleNamespace

from online_study.learning import Controller, Representation
from wide_transfer.envelope_panel import Family
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY
from wide_transfer.panel import REGIMES
from wide_transfer.reset_role_evaluation import Evaluation
from wide_transfer.reset_role_schedule import ARMS, HIGH_PROBABILITY, HISTORY, Reading, trusted_signals
from wide_transfer.reset_role_study import matrix, validate
from wide_transfer.tests.test_localized_repair_transfer import ThreeChanges


class MeasuredChange(ThreeChanges):
    def __init__(self, family, regime, switch, seed):
        super().__init__(family, "dynamics", switch, seed)
        self.visible = regime != "aliased"
        self.when = switch

    def reset(self):
        observation = super().reset()
        edited = self.spent >= self.when
        self.edit = 0 if edited else 10**9
        self.reset_signal = int(edited and self.visible)
        return observation


class ResetRoleTests(unittest.TestCase):
    def test_matrix_requires_the_registered_sixth_law(self):
        families = {name: Family(16, qualified=name != "outside") for name in ("first", "second", "third", "outside")}
        panel = SimpleNamespace(families=families, controls=2, regimes=lambda _: (*REGIMES, "aliased"))
        design = SimpleNamespace(PANEL=panel, DRAWS=range(256), ENGINEERING=256,
                                 SHARDS=dict.fromkeys(families, 16), lock=lambda: "seal")
        self.assertEqual(len(matrix(design)["include"]), 64)
        panel.regimes = lambda _: REGIMES
        with self.assertRaises(ValueError):
            matrix(design)

    def test_missing_and_loss_associated_evidence_are_ineligible(self):
        readings = [Reading(i, i + 1, 3, .8) for i in range(HISTORY)]
        self.assertEqual(trusted_signals(readings, .25), (3,))
        readings[-1] = Reading(HISTORY, HISTORY + 1, 3, .1)
        self.assertEqual(trusted_signals(readings, .25), ())
        self.assertEqual(trusted_signals([Reading(i, i + 1, None, .8) for i in range(HISTORY)], .25), ())

    def test_informative_signal_precedes_hazard_and_alias_leaves_it_live(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        design = Evaluation("reset-role-fixture", {"fixture": Family(16), "control": Family(16, qualified=False)},
                            lambda family: ("dynamics", "aliased") if family == "fixture" else ("unspecified", "misdeclared"),
                            MeasuredChange, lambda _: reference, lambda *_: reference,
                            lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        visible = design.case("fixture", "dynamics", 508)
        aliased = design.case("fixture", "aliased", 508)
        for row, expected in ((visible, LIVE_PROBABILITY), (aliased, HIGH_PROBABILITY)):
            validate(design, row, ("fixture", row["regime"], 508))
            learned = row["learned"]
            self.assertTrue(learned["repair"]["approved"])
            self.assertEqual(len(learned["roles"][ARMS[1]]["raw_losses"]), 1)
            self.assertEqual(learned["roles"][ARMS[1]]["raw_losses"][0][1], expected)
            self.assertGreater(row["outcomes"]["final"]["scores"][ARMS[1]]["value"], .75)
        self.assertEqual(visible["learned"]["alarms"], aliased["learned"]["alarms"])
        for regime in design.regimes("control"):
            validate(design, design.case("control", regime, 508), ("control", regime, 508))
