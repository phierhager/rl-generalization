import unittest

from online_study.worlds import DIAGNOSE, LEFT, RIGHT, SERVICE, State, make_world

from online_motif.study import RepeatedShift, archive, audit, exact_value


def productive_episode(world, mode):
    state = State(mode=mode)
    start = world.observe(state)
    direction = RIGHT if mode == 0 else LEFT
    actions = [DIAGNOSE, *([direction] * world.key_station), SERVICE,
               *([direction] * (world.goal - world.key_station)), SERVICE]
    steps = []
    for t, action in enumerate(actions):
        token = world.actions[action]
        state, outcome = world.advance(state, token, world.horizon - t)
        steps.append((token, token, outcome, None))
    return dict(observation=start, steps=steps)


class MotifTests(unittest.TestCase):
    def test_composes_a_productive_observed_segment(self):
        world = make_world("gated", 64, 51)
        motif, estimate = archive([productive_episode(world, mode) for mode in (0, 1)], world.interface, 0.25)
        self.assertAlmostEqual(estimate, 1.0)
        self.assertAlmostEqual(exact_value(motif, world), 1.0)
        result = audit(motif, world, "original-fixture", 2048)
        self.assertGreater(result["bound"], 0)
        self.assertLessEqual(result["spent"], 2048)

    def test_repeat_shift_harms_the_plan_and_fresh_audit_abstains(self):
        world = make_world("gated", 64, 57)
        motif, _ = archive([productive_episode(world, mode) for mode in (0, 1)], world.interface, 0.25)
        shifted = RepeatedShift(world)
        self.assertLess(exact_value(motif, shifted), 0.25)
        result = audit(motif, shifted, "shift-fixture", 2048)
        self.assertEqual(result["bound"], 0.0)
        self.assertEqual(result["violations"], 0)

    def test_unobserved_mode_reverts_to_fallback(self):
        world = make_world("gated", 64, 61)
        motif, _ = archive([productive_episode(world, 0)], world.interface, 0.25)
        self.assertAlmostEqual(exact_value(motif, world), (1.0 + 0.25) / 2)

    def test_unfinished_segment_cannot_create_a_motif(self):
        world = make_world("gated", 64, 67)
        episode = productive_episode(world, 0)
        episode["steps"].pop()
        self.assertEqual(archive([episode], world.interface, 0.25), (None, 0.25))


if __name__ == "__main__":
    unittest.main()
