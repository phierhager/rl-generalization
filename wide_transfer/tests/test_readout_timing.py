import unittest

from wide_transfer.readout_timing import classify


class ReadoutTimingTest(unittest.TestCase):
    def test_counts_the_edit_on_a_command_before_executing_that_command(self):
        calls = ((100, "by_reset"), (110, "before_first_change"), (111, "before_last_change"),
                 (115, "before_last_change"), (116, "after_last_change"), (119, "after_last_change"),
                 (120, "before_edit"))
        for edit, stage in calls:
            self.assertEqual(classify(100, (110, 113, 115), 120, edit), stage)
