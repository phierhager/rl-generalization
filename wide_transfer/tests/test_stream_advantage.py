import unittest

from wide_transfer.relative_monitor_transfer import AdvantageWatch
from wide_transfer.stream_advantage import AdvantageStream


class StreamAdvantageTest(unittest.TestCase):
    def test_accumulates_a_small_reversal_across_fixed_block_limits(self):
        block, stream = AdvantageWatch(), AdvantageStream()
        for _ in range(352):
            self.assertFalse(block.add(.65, .50))
            self.assertFalse(stream.add(.65, .50))
        detected = None
        for index in range(1, 385):
            self.assertFalse(block.add(.80, .865))
            if stream.add(.80, .865):
                detected = index
                break
        self.assertIsNotNone(detected)
        self.assertLessEqual(detected, 288)

    def test_ties_never_accumulate_loss_evidence(self):
        stream = AdvantageStream()
        self.assertFalse(any(stream.add(.82, .82) for _ in range(1024)))
