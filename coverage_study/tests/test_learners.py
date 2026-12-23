import json
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from coverage_study import agents, families, rule_learner, tasks, train
from coverage_study.agents import AGENTS, configurations
from coverage_study.rule_learner import Role


class LearnerTest(unittest.TestCase):
    def test_selection_matches_the_original_learner(self):
        """The fixture records the original code on two tasks of the panel it failed."""
        fixture = json.loads((Path(__file__).parent/'original_selection.json').read_text())
        for row in fixture:
            candidates = [Role(cue, command, tuple(delays), tuple(tokens)) for cue, command, delays, tokens in row['candidates']]
            selected = [[r.cue, r.command, list(r.delays), list(r.tokens)] for r in rule_learner.select(candidates, row['limit'])]
            self.assertEqual(selected, row['selected'])
        # The original found every context and then kept only two of them.
        self.assertEqual({len(row['selected']) for row in fixture if row['limit'] == 2}, {2})
        self.assertEqual({len(row['selected']) for row in fixture if row['limit'] == 4}, {3})

    def test_rule_learner_lands_on_its_coverage(self):
        family = families.registry()['single']
        for limit, demand, guess in ((2, 1, False), (2, 6, False), (2, 6, True)):
            row, = (r for r in rule_learner.run(family, 1, (demand,), (limit,)) if r['guess'] == guess)
            self.assertEqual(row['chosen'], min(limit, demand))
            self.assertAlmostEqual(row['gain'], row['expected'], delta=.03)

    def test_acting_and_learning_agree(self):
        for name, agent in AGENTS.items():
            params = agents.init(agent, jax.random.key(0))
            xs = jax.random.normal(jax.random.key(1), (9, agents.INPUTS))
            memory, scores = agents.start(agent, 9), []
            for x in xs:
                memory, score, _ = agents.step(agent, params, memory, x)
                scores.append(score)
            with self.subTest(agent=name):
                np.testing.assert_allclose(jnp.stack(scores), agents.sequence(agent, params, xs)[0], atol=1e-5)

    def test_memory_agents_do_not_see_the_future(self):
        for name, agent in AGENTS.items():
            params = agents.init(agent, jax.random.key(0))
            xs = jax.random.normal(jax.random.key(1), (9, agents.INPUTS))
            changed = agents.sequence(agent, params, xs.at[5:].set(0.))[0]
            with self.subTest(agent=name):
                np.testing.assert_allclose(changed[:5], agents.sequence(agent, params, xs)[0][:5], atol=1e-6)

    def test_every_agent_gets_the_same_tuning_budget(self):
        self.assertEqual({len(configurations(name, 5)) for name in AGENTS}, {5})

    def test_checkpoints_hold_the_budget_per_rule(self):
        points = train.checkpoints(1200)
        for demand in tasks.DEMANDS:
            self.assertIn(1200//demand, points)

    def test_training_reports_every_cell(self):
        family = families.registry()['single']
        for name in ('window_ppo', 'gru_q'):
            rows = train.train(name, AGENTS[name], family, [(1, 0), ('surface', 0)], 2)
            self.assertEqual({row['demand'] for row in rows if row['final']}, {1, 'surface'})
            self.assertTrue(all(np.isfinite(row['gain']) for row in rows))


if __name__ == '__main__':
    unittest.main()
