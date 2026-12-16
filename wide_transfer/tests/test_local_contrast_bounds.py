"""Check exact transfer intervals and observable structural contradictions."""

from fractions import Fraction
from unittest import TestCase

from wide_transfer.local_contrast_bounds import InconsistentEvidence, gain_bounds, identify


class LocalContrastTests(TestCase):
    def test_transfer_certifies_an_unmeasured_context_and_reports_its_dependencies(self):
        contexts = ('observed', 'neighbor', 'unseen')
        anchors = {'observed': (.20, .23)}
        links = (('observed', 'neighbor', -.03, .04), ('neighbor', 'unseen', -.02, .01))
        bounds = identify(contexts, anchors, links)
        self.assertEqual((bounds['unseen'].lower, bounds['unseen'].upper), (Fraction('.15'), Fraction('.28')))
        self.assertEqual([(edge.source, edge.target) for edge in bounds['unseen'].lower_path],
                         [('unseen', 'neighbor'), ('neighbor', 'observed'), ('observed', None)])
        self.assertEqual(gain_bounds(bounds, {'neighbor': .5, 'unseen': .4}), (Fraction('.145'), Fraction('.247')))
        weak = identify(contexts, anchors, links[:1])
        self.assertLess(gain_bounds(weak, {'neighbor': .5, 'unseen': .4})[0], 0.)

    def test_inconsistent_local_assumption_has_a_negative_cycle(self):
        with self.assertRaises(InconsistentEvidence) as error:
            identify(('a', 'b'), {'a': (.28, .34), 'b': (-.42, -.38)}, (('a', 'b', -.15, .15),))
        cycle = error.exception.cycle
        self.assertLess(sum(edge.maximum_difference for edge in cycle), 0.)
        self.assertEqual({edge.evidence for edge in cycle}, {'direct evidence', 'local transfer'})
        self.assertTrue(all(lhs.target == rhs.source for lhs, rhs in zip(cycle, (*cycle[1:], cycle[0]), strict=True)))

    def test_inconsistent_transfers_are_detected_without_direct_payoffs(self):
        with self.assertRaises(InconsistentEvidence) as error:
            identify(('a', 'b', 'c'), {}, (('a', 'b', 0., .1), ('b', 'c', 0., .1), ('c', 'a', .1, .2)))
        self.assertEqual(sum(edge.maximum_difference for edge in error.exception.cycle), Fraction('-.1'))

    def test_conditional_harm_can_use_a_unit_range(self):
        bounds = identify(('a', 'b'), {'a': (0., .01)}, (('a', 'b', 0., .02),), limits=(0., 1.))
        self.assertEqual(bounds['b'].upper, Fraction('.03'))
        self.assertEqual(gain_bounds(bounds, {'b': .7}), (Fraction(0), Fraction('.021')))
