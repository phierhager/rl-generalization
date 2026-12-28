import unittest

from online_event import EventWorld, PhasePlan, exact_evaluation, freeze_case, plans
from online_event_study import score
from online_study.worlds import DIAGNOSE, LEFT, RIGHT, SERVICE, State, make_world


def two_deliveries(world, mode):
    state = State(mode=mode)
    start = world.observe(state)
    steps = []
    for changed in (False, True):
        move = LEFT if bool(mode) != changed else RIGHT
        path = [DIAGNOSE, *([move] * world.base.key_station), SERVICE,
                *([move] * (world.base.goal - world.base.key_station)), SERVICE]
        for action in path:
            token = world.base.actions[action]
            state, outcome = world.advance(state, token, world.interface.horizon - len(steps))
            steps.append((token, token, outcome, None))
    return dict(role="probe", observation=start, steps=steps)


class EventTests(unittest.TestCase):
    def test_phase_specific_segments_compose_across_changed_response(self):
        world = EventWorld(make_world("gated", 64, 83), 1)
        evidence = [two_deliveries(world, mode) for mode in (0, 1)]
        plan, estimate, counts = plans(evidence, world.interface, 0.25)
        self.assertAlmostEqual(estimate, 1.0)
        self.assertEqual(sorted(counts), [0, 1])
        restored = PhasePlan.restore(plan.record())
        value, used = exact_evaluation(restored, world)
        self.assertAlmostEqual(value, 1.0)
        self.assertTrue(used.issubset(world.interface.protected))

    def test_twins_share_learning_and_withhold_the_contested_action(self):
        records = [freeze_case("gated", 64, 89, regime, smoke=True) for regime in ("twin_good", "twin_bad")]
        self.assertEqual(records[0]["arms"], records[1]["arms"])
        good, bad = map(score, records)
        self.assertTrue(all(row["contested_gain"] > 0 and not row["contested_approved"] for row in good))
        self.assertTrue(all(row["contested_gain"] < 0 and not row["contested_approved"] for row in bad))

    def test_both_methods_start_from_identical_protected_evidence(self):
        case = freeze_case("delayed", 128, 97, "response_change", smoke=True)
        arms = tuple(case["arms"].values())
        self.assertEqual(arms[0]["prefix_sha"], arms[1]["prefix_sha"])
        self.assertTrue(all(arm["probe_steps"] == 256 for arm in arms))
        self.assertTrue(all(arm["audit"]["spent"] <= 384 for arm in arms))


if __name__ == "__main__":
    unittest.main()
