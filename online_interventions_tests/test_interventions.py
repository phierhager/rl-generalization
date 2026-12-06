import unittest

from online_interventions import edit_options, freeze_case, shorter_actions, try_edit
from online_motif.study import archive
from online_study.experiment import Interaction, UNINFORMATIVE
from online_study.worlds import DIAGNOSE, LEFT, RIGHT, SERVICE, ProtectedEpisodes, State, make_world


class InterventionTests(unittest.TestCase):
    def test_deletions_preserve_opening_and_reward_action(self):
        self.assertEqual(list(shorter_actions((0, 1, 2, 3))), [(0, 3), (0, 2, 3), (0, 1, 3)])
        self.assertEqual(list(shorter_actions((0, 1))), [])

    def test_successful_edit_is_added_to_the_observed_archive(self):
        world = make_world("gated", 64, 69)
        episodes = []
        for mode, move in ((0, RIGHT), (1, LEFT)):
            state = State(mode=mode)
            start = world.observe(state)
            steps = []
            path = [DIAGNOSE, DIAGNOSE, *([move] * world.key_station), SERVICE,
                    *([move] * (world.goal - world.key_station)), SERVICE]
            for t, action in enumerate(path):
                token = world.actions[action]
                state, outcome = world.advance(state, token, world.horizon - t)
                steps.append((token, token, outcome, None))
            episodes.append(dict(observation=start, steps=steps))
        motif, _ = archive(episodes, world.interface, 0.25)
        attempted = set()
        # All shorter candidates that remove movement or service have been tried.
        for cue, script in motif.recipes:
            actions = tuple(a for a, _ in script)
            shortened = actions[:1] + actions[2:]
            attempted.update((motif.anchor, cue, edit) for edit in shorter_actions(actions) if edit != shortened)
        choices = edit_options(motif, attempted)
        environment = ProtectedEpisodes(world, "intervention-fixture")
        learner = Interaction(environment, "agent-fixture", UNINFORMATIVE, "directed", episodes.append)
        self.assertEqual(try_edit(learner, motif, choices, attempted, 64), (True, True))
        refined, _ = archive(episodes, world.interface, 0.25)
        self.assertEqual(min(len(script) for _, script in refined.recipes), len(path) - 1)
        self.assertEqual(environment.violations, 0)

    def test_comparison_opens_with_identical_data_and_respects_budgets(self):
        case = freeze_case("delayed", 64, 73, smoke=True)
        continued, deletions = case["arms"]["continued"], case["arms"]["deletions"]
        self.assertEqual(continued["prefix_hash"], deletions["prefix_hash"])
        for arm in (continued, deletions):
            self.assertEqual(arm["probes"], 256)
            self.assertTrue(all(result["spent"] <= 320 for result in arm["audits"].values()))


if __name__ == "__main__":
    unittest.main()
