import tempfile
import unittest
from itertools import product
from pathlib import Path

from online_study.worlds import COMMIT, REFERENCE_RETURN, State

from online_renewal.__main__ import evaluate, freeze
from online_renewal.report import score
from online_renewal.study import run_case, selected
from online_renewal.worlds import FAMILIES, HORIZONS, WINDOW, exact_return, pair, select_candidate


class PlantTests(unittest.TestCase):
    def test_selected_policy_attains_the_return_ceiling(self):
        for family, horizon, seed in product(FAMILIES, HORIZONS, (3, 5, 7)):
            world, _, _ = pair(family, horizon, seed, "stationary")
            policy = select_candidate(world)
            self.assertTrue(policy.protected(world.interface))
            self.assertEqual(exact_return(world, policy), 1.0)

    def test_twins_match_under_every_protected_action(self):
        for family in FAMILIES:
            good, _, _ = pair(family, 32, 11, "twin_good")
            bad, _, _ = pair(family, 32, 11, "twin_bad")
            self.assertEqual(good.interface, bad.interface)
            for position, mode, action, remaining in product(range(7), (0, 1), good.interface.protected, (1, 16, 32)):
                state = State(position=position, mode=mode)
                self.assertEqual(good.advance(state, action, remaining), bad.advance(state, action, remaining))
            contested = select_candidate(good)
            self.assertEqual(contested.first, good.actions[COMMIT])
            self.assertFalse(contested.protected(good.interface))
            self.assertEqual(exact_return(good, contested), 1.0)
            self.assertEqual(exact_return(bad, contested), 0.0)


class RenewalTests(unittest.TestCase):
    def test_fresh_pairs_prevent_stale_boundary_approval(self):
        family, horizon = "momentum", 32
        seed = next(seed for seed in range(32)
                    if exact_return(pair(family, horizon, seed, "reward")[1], selected(family, horizon, seed))
                    < REFERENCE_RETURN)
        case = run_case(family, horizon, seed, "reward")
        summaries, releases = score(case)
        self.assertTrue(next(row for row in summaries if row["method"] == "persistent")["shift_harm"])
        self.assertFalse(any(row["harmful"] for row in releases if row["method"] in ("targeted", "uniform")))
        self.assertTrue(all(result["spent"] == 3 * WINDOW for result in case["runs"].values()))
        self.assertTrue(all(result["violations"] == 0 for result in case["runs"].values()))

    def test_mild_change_allows_a_fresh_positive_certificate(self):
        family, horizon = "interlocks", 64
        seed = next(seed for seed in range(32) if pair(family, horizon, seed, "reward")[1].goal_payoff == 0.9)
        case = run_case(family, horizon, seed, "reward")
        summaries, _ = score(case)
        self.assertTrue(all(row["post_shift_approved"] and not row["harmful"] for row in summaries))
        targeted = case["runs"]["targeted"]
        self.assertTrue(all(window["pairs"] for window in targeted["evidence"]))

    def test_contested_commitments_get_no_positive_release(self):
        good = run_case("interlocks", 32, 13, "twin_good", smoke=True)
        bad = run_case("interlocks", 32, 13, "twin_bad", smoke=True)
        self.assertEqual(good["runs"], bad["runs"])
        self.assertTrue(all(not row["approved"] for row in score(good)[1]))
        self.assertTrue(all(not row["approved"] for row in score(bad)[1]))

    def test_within_window_shift_exposes_a_valid_lease(self):
        family, horizon = "interlocks", 32
        case = run_case(family, horizon, 17, "within_window")
        release = [row for row in score(case)[1] if row["kind"] == "shift" and row["method"] == "targeted"]
        self.assertEqual(len(release), 1)
        self.assertTrue(release[0]["harmful"])

    def test_scoring_rejects_modified_freeze(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            digest = freeze(output, "momentum", 32, 0, 1, smoke=True)
            evaluate(output, digest)
            self.assertTrue((output / "cases.csv").is_file())
            path = output / "frozen.jsonl.gz"
            with path.open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "artifact hash"):
                evaluate(output, digest)


if __name__ == "__main__":
    unittest.main()
