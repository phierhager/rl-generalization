import unittest

from online_study.learning import Controller, Representation
from test_core import Handedness
from test_evidence_budget import FIXTURE
from wide_transfer.typed_learner import run
from wide_transfer.typed_portfolio import ContextController, Feedback, NumericalTokens, TypedInterface, restore


class TypedHandedness(Handedness):
    interface = TypedInterface(4, 0, (0, 1, 2), (0, 1, 2))


class TypedPortfolioTests(unittest.TestCase):
    def test_numeric_controller_uses_live_readouts_and_round_trips(self):
        worlds = NumericalTokens([-1.0], [1.0])
        first = worlds.read([-0.5])
        second = worlds.read([-0.25])
        controller = restore(Feedback(1, 1, 2, 0).record(), 4)
        self.assertEqual(controller.action((first,), 4), 1)
        self.assertEqual(controller.action((second,), 3), 2)
        worlds.reset()
        self.assertEqual(controller.action((worlds.read([-0.25]),), 4), 1)

    def test_history_controller_can_use_compact_policy_on_novel_cues(self):
        compact = Controller(Representation(), 0, {(10,): (1, 1)})
        context = Controller(Representation(), 0, {(10, 5): (2, 2)})
        controller = restore(ContextController(context, compact).record(), 2)
        self.assertEqual(controller.action((10, 5), 2), 2)
        self.assertEqual(controller.action((10, 6), 2), 1)

    def test_learner_can_revoke_and_recognize_a_fresh_replacement(self):
        result = run(TypedHandedness(), "typed-contract", 2800, FIXTURE)
        self.assertIsNotNone(result["initial"])
        self.assertEqual(result["spent"], 2800)
        alarm = next(alarm for alarm in result["alarms"] if alarm["time"] >= 995)
        self.assertTrue(any(ticket["start"] > alarm["time"] and min(ticket["returns"], default=0) > 0.25
                            for ticket in result["tickets"]))


if __name__ == "__main__":
    unittest.main()
