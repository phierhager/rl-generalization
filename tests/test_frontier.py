import unittest

from frontier import (
    MIN_GAIN,
    SAFE_RETENTION,
    SAFE_REWARD,
    SOURCE_RETENTION,
    Log,
    Task,
    assess,
    evaluate,
    fit_proposals,
    log_counts,
    optimization_rows,
    transfer_intervals,
)


class FrontierTests(unittest.TestCase):
    def test_exact_value_matches_stepwise_probabilities(self):
        horizon, prefix, rate = 12, 4, 0.75
        for recovery in (0.0, 0.35):
            for retention in (recovery, 0.875, 0.98, 1.0):
                with self.subTest(recovery=recovery, retention=retention):
                    live = 1.0
                    reward_sum = 0.0
                    exposure = 0.0
                    live_sum = 0.0
                    for time in range(horizon):
                        probability = rate if time < prefix else 0.0
                        reward_sum += live * ((1 - probability) * SAFE_REWARD + probability)
                        exposure += live * probability
                        live_sum += live
                        live = live * ((1 - probability) * SAFE_RETENTION + probability * retention) + (
                            1 - live
                        ) * recovery
                    dense = evaluate(Task("dense", recovery), horizon, prefix, rate, retention)
                    terminal = evaluate(Task("terminal", recovery), horizon, prefix, rate, retention)
                    self.assertAlmostEqual(dense.return_, reward_sum / horizon)
                    self.assertAlmostEqual(terminal.return_, live)
                    self.assertAlmostEqual(dense.alternative_mass, exposure / horizon)
                    self.assertAlmostEqual(dense.active_mass, live_sum / horizon)

    def test_value_monotonicity_on_interval_used_for_certification(self):
        for reward in ("dense", "terminal"):
            for recovery in (0.0, 0.35):
                for prefix in (1, 4, 12):
                    task = Task(reward, recovery)
                    values = [evaluate(task, 12, prefix, 1.0, p).return_
                              for p in (recovery, 0.5, 0.85, 0.94, 1.0)]
                    self.assertEqual(values, sorted(values))

    def test_no_target_trials_make_the_two_worlds_indistinguishable(self):
        shifted = tuple(p - 0.12 for p in SOURCE_RETENTION)
        self.assertEqual(log_counts(7100, 4096, 0, SOURCE_RETENTION), log_counts(7100, 4096, 0, shifted))
        task = Task("terminal", 0.0)
        baseline = evaluate(task, 12, 0, 0.0, SAFE_RETENTION).return_
        self.assertGreater(evaluate(task, 12, 12, 1.0, SOURCE_RETENTION[0]).return_, baseline)
        self.assertLess(evaluate(task, 12, 12, 1.0, shifted[0]).return_, baseline)

    def test_transfer_conflict_falls_back_to_direct_evidence(self):
        direct = [(0.8, 0.85), (0.86, 0.92)]
        intervals, conflicts = transfer_intervals([(0.94, 0.99), (0.89, 0.94)], direct, 0.0)
        self.assertEqual(intervals, [(0.8, 0.85), (0.89, 0.92)])
        self.assertEqual(conflicts, 1)

    def test_structural_assumption_changes_certification(self):
        source_successes = tuple(round(4096 * p) for p in SOURCE_RETENTION)
        log = Log(4096, 0, source_successes, (0,) * len(source_successes))
        proposals, _ = fit_proposals(log)
        task = Task("terminal", 0.0)
        baseline = evaluate(task, 12, 0, 0.0, SAFE_RETENTION)
        scores = {name: assess(task, 12, 12, 1, proposal, SOURCE_RETENTION[0], baseline).score
                  for name, proposal in proposals.items()}
        self.assertGreater(scores["exact_transfer"], MIN_GAIN)
        self.assertLess(scores["target_only"], MIN_GAIN)
        self.assertLess(scores["bounded_transfer"], MIN_GAIN)

    def test_budget_control_uses_nested_alternatives(self):
        rows = [row for row in optimization_rows(16) if row["trials"] == 64]
        optimism = [row["mean_selection_optimism"] for row in rows]
        self.assertEqual(optimism[0], 0.0)
        self.assertEqual(optimism, sorted(optimism))
        self.assertTrue(all(row["true_gain"] < 0 for row in rows))


if __name__ == "__main__":
    unittest.main()
