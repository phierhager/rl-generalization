"""Check known-law guard limits with delayed and interacting changes."""

from itertools import product
from unittest import TestCase

from wide_transfer.scope_frontier import Path, frontier


class ScopeFrontierTests(TestCase):
    def test_separating_the_same_cue_by_previous_changes_can_restore_gain(self):
        single_cue = (Path(('a', 'b'), .40, (.25, .65, 0.), (0., 0., 1.)),
                      Path(('b',), .60, (.25, .75), (0., 0.)))
        gated_cue = (Path(('a', 'b_after_a'), .40, (.25, .65, 0.), (0., 0., 1.)),
                     single_cue[1])
        pooled = frontier(single_cue, .01)
        causal_context = frontier(gated_cue, .01)
        self.assertEqual(pooled.keys, {'b'})
        self.assertAlmostEqual(pooled.gain, .30)
        self.assertEqual(causal_context.keys, {'a', 'b'})
        self.assertAlmostEqual(causal_context.gain, .46)
        self.assertAlmostEqual(causal_context.exposure, 1.)
        self.assertEqual(causal_context.harm, 0.)

    def test_marginally_safe_path_can_violate_change_conditional_risk(self):
        paths = (Path(('late',), .10, (.25, .85), (0., .2)),
                 Path((), .90, (.25,), (0.,)))
        self.assertIsNone(frontier(paths, .01))

    def test_shared_reference_loss_is_charged_even_if_the_guard_withdraws(self):
        paths = (Path(('good',), .80, (.25, .8), (0., 0.)),
                 Path((), .20, (.25,), (.5,)))
        self.assertIsNone(frontier(paths, .01))

    def test_optimum_matches_all_scopes_on_a_finite_repeated_key_law(self):
        paths = (Path(('a', 'a', 'b'), .40, (.3, .5, .7, .9), (0., 0., 0., .3)),
                 Path(('c', 'b'), .30, (.3, .6, .65), (0., .04, 0.)),
                 Path(('b',), .30, (.3, .5), (0., 0.)))
        feasible = []
        for on in product((False, True), repeat=3):
            scope = {key for key, keep in zip(('a', 'b', 'c'), on, strict=True) if keep}
            kept = [next((index for index, key in enumerate(path.keys) if key not in scope), len(path.keys))
                    for path in paths]
            gain = sum(path.mass * (path.payouts[n] - path.payouts[0]) for path, n in zip(paths, kept, strict=True))
            harm = sum(path.mass * path.harms[n] for path, n in zip(paths, kept, strict=True))
            exposure = sum(path.mass for path, n in zip(paths, kept, strict=True) if n)
            if gain >= .05 and harm <= .05 * exposure:
                feasible.append((sum(path.mass * n for path, n in zip(paths, kept, strict=True)), gain))
        self.assertAlmostEqual(frontier(paths, .05).changes, max(item[0] for item in feasible))
        self.assertAlmostEqual(frontier(paths, .05, objective='gain').gain, max(item[1] for item in feasible))
