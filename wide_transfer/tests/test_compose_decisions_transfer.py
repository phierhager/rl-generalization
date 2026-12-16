import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.compose_decisions_evaluation import Evaluation
from wide_transfer.compose_decisions_study import validate
from wide_transfer.compose_decisions_transfer import choose
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import Family
from wide_transfer.observed_decision_transfer import TrialOutcome


class CoupledChoices:
    def __init__(self, _family, regime, _switch, _seed):
        self.interface = EnvelopeInterface(16, 0, (0, 1, 2), (0, 1, 2), 0, (), fixed_retreat=.25,
                                           early_exit_floor=.25, terminal_rewards_only=True)
        self.spent = self.blocked = 0
        self.harmful = regime == "dynamics"

    def reset(self):
        self.spent += 1
        self.age = self.changes = 0
        self.raw = 0.
        return 0

    def step(self, action):
        self.spent += 1
        self.changes += int(action == 2 and self.age in (0, 3))
        self.age += 1
        done = self.age == 10 or action == 0
        if done:
            self.raw = .25 if action == 0 else 0. if self.harmful and self.changes == 2 else .50 + .25 * self.changes
        return action, Outcome(0, max(.25, self.raw) if done else 0., 0, done)

    def truncate(self):
        pass

    def close(self):
        pass


class ComposeDecisionTests(unittest.TestCase):
    def test_one_supported_decision_is_preserved(self):
        path = (0,) * 9
        evidence = {None: [TrialOutcome(.5, path)], (0, 2): [TrialOutcome(.9, path)], (7, 2): [TrialOutcome(.40, path)]}
        options = choose(evidence)
        self.assertEqual(options["single_feedback"], ((0, None, ((0, 2),)),))
        self.assertEqual(options["single_feedback"], options["composed_feedback"])

    def test_raw_audit_rejects_harmful_composition_with_identical_single_step_outcomes(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        panel = Evaluation("compose-test", {"fixture": Family(16), "control": Family(16, qualified=False)},
                           lambda f: ("stationary", "dynamics") if f == "fixture" else ("unspecified", "misdeclared"),
                           CoupledChoices, lambda _: reference, lambda *_: reference,
                           lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        safe = panel.case("fixture", "stationary", 421)
        harmful = panel.case("fixture", "dynamics", 421)
        for row in (safe, harmful):
            validate(panel, row, ("fixture", row["regime"], 421))
            self.assertEqual(row["component_values"], [.75, .75])
            self.assertTrue(row["arms"]["single_feedback"]["gates"]["final"]["approved"])
            self.assertFalse(row["arms"]["composed_feedback"]["paid"])
        self.assertEqual(safe["arms"]["single_feedback"], harmful["arms"]["single_feedback"])
        self.assertEqual(safe["arms"]["composed_feedback"]["template"], harmful["arms"]["composed_feedback"]["template"])
        self.assertTrue(safe["arms"]["composed_feedback"]["gates"]["final"]["approved"])
        self.assertEqual(safe["composition_residual"], 0.)
        self.assertFalse(harmful["arms"]["composed_feedback"]["gates"]["final"]["approved"])
        self.assertEqual(harmful["composition_residual"], -1.)
        for law in panel.regimes("control"):
            validate(panel, panel.case("control", law, 421), ("control", law, 421))
