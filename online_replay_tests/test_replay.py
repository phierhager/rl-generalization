import json
import unittest
from random import Random

from online_replay import PrefixArchive, context, freeze_case, task
from online_replay_study import score
from online_study.learning import signature
from online_study.worlds import ProtectedEpisodes


class ReplayTests(unittest.TestCase):
    def test_routes_match_opening_cues_and_respect_budget(self):
        library = PrefixArchive([1, 2], Random(7))
        opening = (1, (4, 0.0, 0))
        matching = [opening, (2, (5, 0.0, 0))]
        different = [(1, (7, 0.0, 0)), (2, (8, 0.0, 0))]
        known = context(3, matching, 0)
        library.remember(known, matching)
        library.remember(context(3, different, 0), different)
        library.visits[known, 1] = 4
        self.assertEqual(library.route(3, opening, 4), (tuple(matching), 2))
        self.assertEqual(library.route(3, opening, 3), ((opening,), None))

    def test_disagreeing_outcome_invalidates_prefix_before_branch(self):
        world = task("gated", 64, 13, "stationary")
        environment = ProtectedEpisodes(world, "test")
        actions = [token for token in world.interface.protected if token != world.interface.fallback]
        library = PrefixArchive(actions, Random(11))
        anchor = environment.reset()
        action, result = environment.step(actions[0])
        opening = (action, signature(result))
        prefix = (opening, (actions[1], (-99, 0.0, 0)))
        steps = [(64, action, result)]
        library.follow(environment, anchor, 64, 64, prefix, actions[2], steps, [opening], 0)
        self.assertEqual(library.replays, 1)
        self.assertEqual(library.verified, 0)
        self.assertEqual(environment.violations, 0)

    def test_matched_budgets_and_score_round_trip(self):
        case = json.loads(json.dumps(freeze_case("gated", 64, 19, "stationary", smoke=True)))
        rows = score(case)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["probes"] == 256 for row in rows))
        self.assertTrue(all(row["screen_steps"] + row["confirmation_steps"] <= 512 for row in rows))
        self.assertEqual(case["arms"]["short_episodes"]["replays"], 0)


if __name__ == "__main__":
    unittest.main()
