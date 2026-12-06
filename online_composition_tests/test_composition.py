import json
import unittest

from online_composition import compose
from online_composition_study import freeze_case, score
from online_study.worlds import Interface, Outcome


def episode(actions_and_observations):
    steps = [(a, a, Outcome(o, 0.2 if o == 0 else 0.0, 0, False), None)
             for a, o in actions_and_observations]
    return dict(observation=0, role="probe", steps=steps)


class CompositionTests(unittest.TestCase):
    def test_shortest_productive_route_stitches_observed_edges(self):
        interface = Interface(64, 0, (0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5))
        long_route = episode([(1, 1), (2, 2), (3, 3), (2, 4), (4, 0)])
        shortcut = episode([(1, 1), (2, 2), (5, 4)])
        forecast, plan = compose([long_route, shortcut], interface, 0.25)[0]
        self.assertAlmostEqual(forecast, 1.0)
        (cue, route), = plan.pooled.recipes
        self.assertEqual(cue, 1)
        self.assertEqual([action for action, _ in route], [1, 2, 5, 4])
        self.assertEqual(route[-1][1], (0, 0.2, 0))

    def test_stitched_comparison_uses_shared_fit_evidence(self):
        case = json.loads(json.dumps(freeze_case("delayed", 16, 59, "stationary", smoke=True)))
        rows = score(case)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["fit_steps"] <= 256 for row in rows))
        case["arms"]["composed"]["fit_sha"] = "different observations"
        with self.assertRaisesRegex(ValueError, "original fitting evidence"):
            score(case)


if __name__ == "__main__":
    unittest.main()
