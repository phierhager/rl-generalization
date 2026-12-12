import json
import unittest

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.repeated_action_evaluation import assessment
from wide_transfer.repeated_action_fit import RepeatedActionFit, repeated
from wide_transfer.structured_fit import restore
from wide_transfer.tests.test_improvement_learner import TwoActions


class RepeatedActionFitTests(unittest.TestCase):
    def test_program_keeps_the_same_action_and_deadline_after_restore(self):
        world = TwoActions(False)
        fit = RepeatedActionFit(world.interface, "repeated-action-test", 0.25)
        fit.advance(world, 64, 64)
        self.assertEqual(world.spent, 64)
        self.assertEqual({action: len(samples) for action, samples in fit.repeated.items()}, {0: 2, 1: 2})
        record = json.loads(json.dumps(DeadlineController(fit.bank()["repeated_action"]).record()))
        self.assertTrue(repeated(record))
        recovered = restore(record, world.interface.horizon)
        self.assertEqual(recovered.action((12345,), 5), 0)
        self.assertEqual(recovered.action((12345,), 1), 127)

    def test_both_paired_gates_are_needed_in_the_same_family(self):
        common = dict(qualified=True, gain_pass=True, risk_pass=True, mechanism_observed=True,
                      fraction_lower=0.9, preserved=True)
        rows = [dict(common, family=family, regime=regime, delta_pass=(family == "a") == (regime == "actions"))
                for family in ("a", "b") for regime in ("stationary", "actions")]
        self.assertFalse(assessment(rows)["passed"])
        rows[0]["delta_pass"] = True
        self.assertTrue(assessment(rows)["passed"])
        rows[-1]["preserved"] = False
        self.assertFalse(assessment(rows)["passed"])
