import json
import unittest

from online_source_screen import freeze_case, rank_sources
from online_source_screen_study import score


def trial(productive, length):
    return dict(status="productive" if productive else "contradiction", tape=[None] * length)


class SourceScreenTests(unittest.TestCase):
    def test_candidate_cannot_trade_away_a_matched_success(self):
        observed = [trial(True, 8), trial(False, 4), trial(False, 5)]
        weaker = [trial(False, 4), trial(True, 5), trial(True, 5)]
        stronger = [trial(True, 7), trial(True, 5), trial(False, 4)]
        self.assertEqual(rank_sources([observed, weaker, stronger]), 2)
        self.assertEqual(rank_sources([observed, weaker]), 0)

    def test_frozen_sources_share_fit_and_respect_budget(self):
        case = json.loads(json.dumps(freeze_case("gated", 128, 71, "response_change", smoke=True)))
        self.assertEqual(len(score(case)), 4)
        case["arms"]["tested"]["allowance"] += 1
        with self.assertRaisesRegex(ValueError, "assigned interaction budget"):
            score(case)


if __name__ == "__main__":
    unittest.main()
