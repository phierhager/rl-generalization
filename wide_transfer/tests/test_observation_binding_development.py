import unittest

import numpy as np

from wide_transfer.observation_binding_development import identify, profiles


class ObservationBindingTest(unittest.TestCase):
    def test_match_can_recover_public_words_when_all_identifiers_change(self):
        actions = ('wait', 'drive', 'wait', 'drive')
        archived = [((9, 9, 12, 12, 77), actions, 0.)] * 8
        observed = [((43, 43, -5, -5, 18), actions, 1.)] * 8
        old = profiles(archived, actions[:2], 4)
        new = profiles(observed, actions[:2], 4)
        self.assertEqual(identify(old, new), {43: 9, -5: 12})

    def test_ambiguous_exchange_leaves_both_readings_unmatched(self):
        indistinguishable = (.5, .1, np.array([.5, .5]), np.array([.1]))
        old = {9: indistinguishable, 12: indistinguishable}
        new = {43: indistinguishable, -5: indistinguishable}
        self.assertEqual(identify(old, new), {})
