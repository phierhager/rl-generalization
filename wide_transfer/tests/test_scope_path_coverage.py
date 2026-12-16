"""Check exact prefix retention and the consequences of unmeasured withdrawals."""

from itertools import product
from math import prod
from unittest import TestCase

from wide_transfer.scope_coverage_forecast import forecast as one_step
from wide_transfer.scope_path_coverage import forecast


class ScopePathCoverageTests(TestCase):
    def test_matches_single_decision_calculation(self):
        fitting = ((('a',), False, .72), (('a',), True, .08), ((), False, .20))
        deployment = ((('a',), (False, False), .72), (('a',), (False, True), .08), ((), (False,), .20))
        actual = forecast(fitting, deployment, 16, 3)
        expected = one_step((.80,), (.1,), 16, 3)
        self.assertAlmostEqual(actual.exposure, expected.exposure)
        self.assertAlmostEqual(actual.completion, expected.exposure)
        self.assertAlmostEqual(actual.harm_lower, expected.raw_harm)
        self.assertAlmostEqual(actual.harm_upper, expected.raw_harm)
        self.assertAlmostEqual(actual.exposed_harm_upper, expected.conditional_harm)

    def test_group_membership_counts_once_per_fitting_episode(self):
        fitting = ((('a', 'b', 'a'), False, 1.),)
        deployment = ((('a', 'b'), (False, True, False), 1.),)
        groups = {'a': 'shared', 'b': 'shared'}
        self.assertEqual(forecast(fitting, deployment, 1, 2, groups).completion, 0.)
        actual = forecast(fitting, deployment, 2, 2, groups)
        self.assertEqual(actual.completion, 1.)
        self.assertEqual(actual.changes, 2.)
        self.assertEqual(actual.harm_upper, 0.)

    def test_keeps_correlation_and_bounds_unobserved_prefix_harm(self):
        fitting = ((('a', 'b'), False, .35), (('a',), False, .25), (('a', 'b'), True, .05), ((), False, .35))
        forward = (('a', 'b'), (False, None, True), 1.)
        actual = forecast(fitting, [forward], 4, 2)
        any_admitted = both_admitted = 0.
        for rows in product(fitting, repeat=4):
            mass = prod(row[2] for row in rows)
            accepted = {key for key in ('a', 'b') if sum(key in keys for keys, _, _ in rows) >= 2
                        and not any(key in keys and loss for keys, loss, _ in rows)}
            any_admitted += mass * ('a' in accepted)
            both_admitted += mass * (accepted == {'a', 'b'})
        self.assertAlmostEqual(actual.exposure, any_admitted)
        self.assertAlmostEqual(actual.completion, both_admitted)
        self.assertAlmostEqual(actual.changes, any_admitted + both_admitted)
        self.assertAlmostEqual(actual.withdrawals, 1. - both_admitted)
        self.assertAlmostEqual(actual.harm_lower, both_admitted)
        self.assertAlmostEqual(actual.harm_upper, any_admitted)
        reverse = (('b', 'a'), forward[1], 1.)
        reversed_order = forecast(fitting, [reverse], 4, 2)
        self.assertAlmostEqual(reversed_order.completion, both_admitted)
        self.assertLess(reversed_order.exposure, any_admitted)
        self.assertAlmostEqual(reversed_order.harm_lower, reversed_order.harm_upper)

    def test_withholding_first_change_reverts_for_the_whole_episode(self):
        fitting = ((('second',), False, 1.),)
        deployment = ((('first', 'second'), (False, False, True), 1.),)
        actual = forecast(fitting, deployment, 6, 2)
        self.assertEqual(actual.exposure, 0.)
        self.assertEqual(actual.completion, 0.)
        self.assertEqual(actual.withdrawals, 1.)
        self.assertIsNone(actual.exposed_harm_upper)

    def test_time_pooling_retains_more_safe_paths_and_can_concentrate_harm(self):
        paths = tuple(path for first, second in (('a', 'b'), ('b', 'a'))
                      for path in product((f'{first}e{i}' for i in range(3)), (f'{second}l{i}' for i in range(3))))
        independent = 1. / len(paths)
        groups = {key: key[0] for path in paths for key in path}
        benign = [(path, False, independent) for path in paths]
        fresh = [(path, (False, None, False), mass) for path, _, mass in benign]
        separate = forecast(benign, fresh, 16, 2)
        self.assertAlmostEqual(separate.completion, .6159861588207817)
        self.assertAlmostEqual(separate.harm_upper, separate.exposure - separate.completion)
        self.assertAlmostEqual(forecast(benign, fresh, 16, 2, groups).completion, 1.)
        vulnerable = [(path, all(key.endswith('2') for key in path), independent) for path in paths]
        fresh = [(path, (False, None, loss), mass) for path, loss, mass in vulnerable]
        separate = forecast(vulnerable, fresh, 16, 2)
        pooled = forecast(vulnerable, fresh, 16, 2, groups)
        self.assertAlmostEqual(pooled.exposed_harm_upper, 1. / 9.)
        self.assertLess(pooled.completion, separate.completion)
