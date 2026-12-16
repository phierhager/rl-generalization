import json
import unittest
from unittest.mock import patch

from online_screening import freeze_case, return_screen, task
from online_screening_study import score


class ScreeningTests(unittest.TestCase):
    def test_round_robin_and_model_tie_break(self):
        world = task("gated", 64, 17, "stationary")
        policies = {"first": 0.25, "second": 0.25, "third": 0.25}

        def finish(value, observation, horizon, transition):
            transition(world.interface.fallback, horizon)
            return value

        with patch("online_screening.execute", side_effect=finish):
            result = return_screen(policies, world, "screen-test", 75)
        self.assertEqual(result["selected"], "first")
        self.assertEqual([len(trials) for trials in result["pairs"].values()], [1, 1, 1])
        self.assertEqual(result["spent"], 12)

    def test_screen_selects_empirical_return_and_seals_independent_audits(self):
        world = task("delayed", 128, 23, "response_change")

        def finish(value, observation, horizon, transition):
            transition(world.interface.fallback, horizon)
            return value

        with patch("online_screening.execute", side_effect=finish):
            result = return_screen({"forecast": 0.25, "alternative": 0.6}, world, "screen-test", 170)
        self.assertEqual(result["selected"], "alternative")
        with patch("online_screening.audit", return_value=dict(bound=0, spent=0, violations=0, pairs=[])) as trial:
            case = freeze_case("delayed", 128, 29, "response_change", smoke=True)
        self.assertEqual(trial.call_count, 3)
        for call in trial.call_args_list:
            self.assertTrue(call.args[2].startswith("confirmation:"))
        self.assertEqual(case["confirmations"]["return_screen"]["allowance"], 512 - case["screen"]["spent"])

    def test_frozen_bank_round_trip_preserves_budget_and_rejects_modified_ranking(self):
        case = json.loads(json.dumps(freeze_case("gated", 64, 31, "stationary", smoke=True)))
        rows = score(case)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["violations"] == 0 for row in rows))
        self.assertTrue(all(row["screen_steps"] + row["confirmation_steps"] <= 512 for row in rows))
        case["ranking"].append("unexpected")
        with self.assertRaisesRegex(ValueError, "frozen bank or ranking"):
            score(case)


if __name__ == "__main__":
    unittest.main()
