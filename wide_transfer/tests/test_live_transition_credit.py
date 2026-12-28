import unittest
from random import Random

from wide_transfer import live_transition_credit as live
from wide_transfer.protected_transition_credit import TAG


class TransportReceiptTests(unittest.TestCase):
    def test_requires_independent_second_screen_for_the_final_selection(self):
        rules = (((TAG, 'feedback', (6, 9), ((1, 2),)), ()),)
        expected = live.bank(rules, (1, 2))[1][1]
        random = Random('transition-repair-screen:proof')
        first = [0, 1]
        random.shuffle(first)
        second = [1, 0]
        random.shuffle(second)
        records = [(stage, index, .4 if index == 0 else .9, 8, True)
                   for stage, order in ((1, first), (2, second)) for index in order]
        evidence = dict(anchor=.5, resets=records, chosen=1)
        self.assertEqual(live.verify_screen(evidence, rules, (1, 2), .3, .5, 'proof', 8), (expected, True))
        with self.assertRaises(ValueError):
            live.verify_screen(dict(evidence, chosen=0), rules, (1, 2), .3, .5, 'proof', 8)


if __name__ == '__main__':
    unittest.main()
