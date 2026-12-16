"""Check mode allocation, decision-specific nomination, and paired stopping."""

import unittest

from wide_transfer.repeated_veto import matches, nominate
from wide_transfer.repetition_assay import FIT_RESETS, ModeAllocation, decision


class RepetitionAssayTest(unittest.TestCase):
    def test_mode_order_responds_to_raw_loss_only_on_relevant_paths(self):
        counts = []
        for adaptive in (False, True):
            schedule = ModeAllocation((None, 'left', 'right'), 'assay-fixture', adaptive)
            records = []
            for _ in range(FIT_RESETS):
                mode = schedule.choose()
                events = ((6, 3, True),) if mode == 'right' else ()
                record = (12, 0., events, mode is not None)
                schedule.add(mode, record)
                records.append(record)
            veto, mode = schedule.select(records)
            self.assertEqual(mode, 'right')
            self.assertTrue(matches((6, 3, True), veto))
            self.assertEqual(sum(schedule.counts.values()), FIT_RESETS)
            counts.append(schedule.counts)
        self.assertLessEqual(max(counts[0].values()) - min(counts[0].values()), 1)
        self.assertGreater(counts[1]['right'], counts[0]['right'])

    def test_veto_can_use_history_to_preserve_a_benign_earlier_command(self):
        bad = ((6, 3, True),)
        benign = ((6, 2, True), (10, 3, True))
        samples = [(11, 0., bad, True)] * 3 + [(11, .8, benign, False)] * 12
        veto = nominate(samples)
        self.assertTrue(matches(bad[0], veto))
        self.assertFalse(any(matches(event, veto) for event in benign))
        self.assertIsNone(nominate(samples[1:]))

    def test_pair_comparison_stops_only_for_validated_benefit_or_futility(self):
        self.assertIsNone(decision(0, 0, 10))
        self.assertIsNone(decision(4, 0, 10))
        self.assertTrue(decision(5, 0, 10))
        self.assertFalse(decision(0, 4, 0))


if __name__ == '__main__':
    unittest.main()
