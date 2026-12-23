import unittest
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from coverage_study import controllers, families, tasks
from coverage_study.tasks import LOTS


class TaskTest(unittest.TestCase):
    def test_every_family_meets_its_reference_points(self):
        for family in families.registry().values():
            with self.subTest(family=family.name):
                families.check(family, episodes=2048)

    def test_known_coverage_earns_the_ceiling(self):
        family = families.registry()['single']
        for rules, demand in product((1, 2, 3, 4, 6), (4, 6, 12)):
            task = tasks.instance(jax.random.key(rules), demand)
            table = controllers.known(family, task, rules)
            gains = np.asarray(controllers.evaluate(family, task, table, jax.random.key(1), 4096)[0])
            self.assertAlmostEqual(gains.mean(), (1+min(rules, demand)/demand)/2, delta=5*gains.std()/64+1e-6)

    def test_surface_control_has_twelve_cues_and_one_rule(self):
        family = families.registry()['single']
        task = tasks.instance(jax.random.key(0), 1, LOTS)
        state, _ = tasks.reset(family, task, jax.random.key(1))
        self.assertEqual(len(set(np.asarray(state.cue).tolist())), LOTS)
        self.assertEqual(set(np.asarray(task.rule_of_cue).tolist()), {0})

    def test_wrong_measuring_action_gives_no_reading(self):
        family = families.registry()['single']
        task = tasks.instance(jax.random.key(0), 1)
        right = int(task.measure[0])
        for command, expected in ((right, 1.), (right % 4+1, 0.)):
            table = controllers.constant(family, 0)._replace(measure=jnp.full(LOTS, command))
            acquired = np.asarray(controllers.evaluate(family, task, table, jax.random.key(2), 16)[2])
            self.assertEqual(acquired.mean(), expected)

    def test_reward_arrives_only_at_the_end(self):
        family = families.registry()['pair']
        task = tasks.instance(jax.random.key(0), 3)
        table = controllers.known(family, task, 3)
        state, _, (_, _, rewards) = tasks.rollout(family, task, jax.random.key(3), controllers.start(),
                                                  lambda m, o, k: controllers.act(table, m, o, k))
        self.assertTrue((np.asarray(rewards)[:-1] == 0).all())
        self.assertAlmostEqual(float(rewards[-1]), float(state.credit), places=6)


if __name__ == '__main__':
    unittest.main()
