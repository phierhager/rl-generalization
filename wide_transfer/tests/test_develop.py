import unittest

from online_study.experiment import UNINFORMATIVE
from online_study.learning import LearningState, PlanningModel
from online_study.worlds import Interface, Outcome
from wide_transfer.develop import MultiscaleExplorer, aligned_plan


class DevelopmentTests(unittest.TestCase):
    def test_exact_delayed_plan_changes_when_it_targets_the_audited_objective(self):
        horizon = 300
        interface = Interface(horizon, 0, (0, 1), (0, 1))
        learner = LearningState(interface, UNINFORMATIVE)
        learner.fallback_returns.append(0.25)
        steps = [(horizon - step, 1, Outcome(step + 1, float(step + 1 == horizon), 0, step + 1 == horizon))
                 for step in range(horizon)]
        learner.learn(0, steps)
        model = PlanningModel(learner.models[0], learner)
        self.assertEqual(model.plan().action((0,), horizon), 0)
        self.assertEqual(aligned_plan(model).action((0,), horizon), 1)

    def test_exploration_duration_ends_at_episode_boundary(self):
        explorer = MultiscaleExplorer((1, 2), "duration", 16)
        self.assertEqual(explorer.durations, (1, 2, 4, 8, 16))
        explorer.held, explorer.remaining = 1, 4
        self.assertEqual(explorer.action(91), 1)
        explorer.reset()
        self.assertEqual(explorer.remaining, 0)
        self.assertIsNone(explorer.held)


if __name__ == "__main__":
    unittest.main()
