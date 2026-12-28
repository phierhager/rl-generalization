import json
import unittest

from online_event import EventWorld, PhasePlan, exact_evaluation
from online_motif.study import Motif
from online_repair import GoalChangeWorld, freeze_case, repaired_candidates, screen
from online_repair_study import score
from online_study.learning import signature
from online_study.worlds import DIAGNOSE, LEFT, RIGHT, SERVICE, State, make_world


def productive_motif(world):
    recipes = []
    for mode, move in ((0, RIGHT), (1, LEFT)):
        state = State(mode=mode)
        path = [DIAGNOSE, *([move] * world.key_station), SERVICE,
                *([move] * (world.goal - world.key_station)), SERVICE]
        steps = []
        for t, action in enumerate(path):
            token = world.actions[action]
            state, outcome = world.advance(state, token, world.horizon - t)
            steps.append((token, signature(outcome)))
        recipes.append((steps[0][1][0], tuple(steps)))
    return Motif(world.observe(State()), world.interface.fallback, world.actions[DIAGNOSE], tuple(recipes))


class RepairTests(unittest.TestCase):
    def test_action_swap_recovers_reversed_response_and_preserves_guards(self):
        world = make_world("gated", 128, 11)
        motif = productive_motif(world)
        actions = sorted(set(world.interface.protected) - {world.interface.fallback})
        variants = dict(repaired_candidates(motif, actions))
        self.assertEqual(len(variants), 4)
        chosen = next(candidate for key, candidate in variants.items() if key.endswith("after-3"))
        original = PhasePlan(motif.fallback, motif, ())
        changed = EventWorld(world, 3)
        self.assertAlmostEqual(exact_evaluation(chosen, changed)[0], 1.0)
        self.assertAlmostEqual(exact_evaluation(original, changed)[0], 0.3)
        self.assertNotEqual(exact_evaluation(chosen, GoalChangeWorld(world, 3))[0], 1.0)
        for (_, a), (_, b) in zip(motif.recipes, chosen.by_phase[0][1].recipes, strict=True):
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[-1], b[-1])
            self.assertEqual([result for _, result in a], [result for _, result in b])

    def test_progress_cutoff_charges_only_the_observed_prefix(self):
        world = make_world("gated", 128, 19)
        motif = productive_motif(world)
        policies = {"ordinary": PhasePlan(motif.fallback, motif, ())}
        full = screen(policies, world, "screen-test", 131)["pairs"]["ordinary"][0]
        capped = screen(policies, world, "screen-test", 131, 5)["pairs"]["ordinary"][0]
        self.assertAlmostEqual(full["value"], 1.0)
        self.assertAlmostEqual(capped["value"], 0.5)
        self.assertEqual(len(capped["arrivals"]), 5)
        self.assertEqual(capped["spent"], capped["candidate_steps"] + 2)
        self.assertLess(capped["spent"], full["spent"])

    def test_frozen_case_preserves_independent_confirmation_allowance(self):
        case = json.loads(json.dumps(freeze_case("delayed", 128, 23, "goal_change", smoke=True)))
        rows = score(case)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["screen_steps"] + row["confirmation_steps"] <= 512 for row in rows))
        self.assertTrue(all(row["violations"] == 0 for row in rows))
        case["arms"]["expanded_progress"]["allowance"] += 1
        with self.assertRaisesRegex(ValueError, "assigned interaction budget"):
            score(case)


if __name__ == "__main__":
    unittest.main()
