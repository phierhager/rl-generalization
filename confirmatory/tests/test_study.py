import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory import evaluation
from confirmatory.benchmarks import (
    BRANCH_TERMINAL, PUBLIC_DEVELOPMENT, branch_parameters, branch_transition, controlled,
    public_cohorts, reset_seeds,
)
from confirmatory.calibration import FEATURES, predictor_factory
from confirmatory.candidates import Case
from confirmatory.learner import Encoding, Model, candidate_tables, expected_returns, fit_offline
from confirmatory.report import curve_table, frontier_table
from confirmatory.study import cases, evaluate_case, freeze_case


class StudyTests(unittest.TestCase):
    def test_exact_value_and_unsupported_mass_match_three_moves(self):
        seed, horizon = 51000, 4
        parameters = branch_parameters(seed, "within")
        transition = branch_transition(parameters)
        tables = np.zeros((2, horizon, 9), dtype=np.uint8)
        tables[1, :3] = 2
        returns, mass, _, _ = evaluation.tabular(tables, seed, "within", 0.0, transition)
        right = parameters[1]
        np.testing.assert_allclose(returns, [0.4, right ** 3])
        self.assertAlmostEqual(mass[1], (1 + right + right ** 2) / horizon)
        model = Model(transition, np.zeros((9, 3)))
        initial = np.eye(9)[0]
        np.testing.assert_allclose(expected_returns((model,), tables, BRANCH_TERMINAL, initial)[0], returns)
        shifted, *_ = evaluation.tabular(tables, seed, "outside", 0.0, transition)
        self.assertLess(shifted[1], shifted[0])

    def test_logging_mask_matches_the_true_unsupported_actions(self):
        branch = controlled("branching", 41000, 0.0, 0.5, 256).log
        continuous = controlled("continuous", 41000, 0.0, 0.5, 256).log
        self.assertEqual(len(branch.actions), 256)
        self.assertTrue(np.all(branch.actions[~branch.source] == 0))
        self.assertTrue(np.all(np.abs(continuous.actions[~continuous.source]) <= 0.5))
        self.assertTrue(np.any(branch.actions[branch.source] > 0))
        self.assertTrue(np.any(np.abs(continuous.actions[continuous.source]) > 0.5))

    def test_spaced_candidates_respect_budget_and_spacing(self):
        horizon = 32
        proposal = np.ones((horizon, 3), dtype=np.uint8)
        advantage = np.column_stack((np.ones(horizon), np.zeros(horizon), np.zeros(horizon)))
        baseline = np.zeros(3, dtype=np.uint8)
        tables = candidate_tables(proposal, advantage, baseline, 0.5, 51000, True)
        for i, table in enumerate(tables):
            slots = np.flatnonzero(np.any(table != baseline, axis=1))
            self.assertLessEqual(len(slots), 16)
            self.assertTrue(np.all(np.diff(slots) > (1, 3, 7)[i % 3]))

    def test_harm_denominator_excludes_fallbacks(self):
        common = dict(condition="primary", family="branching", method="joint", budget=0.25)
        harm = dict(common, deployed=True, harmful=True, gain=-0.1, mass=0.2)
        fallback = dict(common, deployed=False, harmful=False, gain=0.0, mass=0.0)
        mixed = curve_table([harm, fallback])[0]
        self.assertEqual(mixed["conditional_harm"], 1.0)
        self.assertEqual(mixed["deployment_rate"], 0.5)
        self.assertAlmostEqual(mixed["mean_mass"], 0.1)
        abstained = curve_table([fallback])[0]
        self.assertIsNone(abstained["conditional_harm"])
        self.assertEqual(frontier_table([abstained])[0]["frontier_mass"], 0.0)

    def test_episode_and_synthetic_draw_splits_are_disjoint(self):
        cohorts = public_cohorts(range(1040))
        development = set(np.concatenate(cohorts[:PUBLIC_DEVELOPMENT]))
        heldout = set(np.concatenate(cohorts[PUBLIC_DEVELOPMENT:]))
        self.assertFalse(development & heldout)
        self.assertEqual(len(development | heldout), 1040)
        for profile in ("smoke", "full"):
            dev = {case.seed for case in cases(profile, "development", ("branching",))}
            hold = {case.seed for case in cases(profile, "heldout", ("branching",))}
            self.assertFalse(dev & hold)

    def test_calibration_excludes_the_target_family_and_generator(self):
        training = []
        for family in ("branching", "continuous", "pendulum"):
            for generator in ("model", "value"):
                features = {name: 0.2 for names in FEATURES.values() for name in names}
                training.append(dict(features, split="development", family=family, method="audit",
                                     generator=generator, raw_gain=0.03, raw_mass=0.10))
        predict = predictor_factory(training)
        candidate = dict(training[0], candidate_id="heldout", split="heldout")
        forecast = predict([candidate], "branching")[0]
        self.assertEqual(forecast["coverage_training_families"], "continuous,pendulum")
        self.assertEqual(forecast["coverage_training_candidates"], 4)
        self.assertEqual(forecast["coverage_other_generator_training_candidates"], 2)
        with self.assertRaisesRegex(ValueError, "development data only"):
            predictor_factory([candidate])

    def test_public_evaluation_pairs_reset_seeds(self):
        class FakeSimulator:
            def __init__(self):
                self.seeds = []

            def reset(self, *, seed):
                self.seeds.append(seed)
                return np.zeros(1), {}

            def step(self, action):
                return np.zeros(1), 1.0, True, False, {}

            def close(self):
                pass

        class Corpus:
            def recover_environment(self, *, eval_env):
                return simulator

        simulator = FakeSimulator()
        encoding = Encoding(np.array([[0.0], [1e6]]), np.zeros(1), np.ones(1), np.array([0.0, 1.0]),
                            np.zeros((2, 2), dtype=bool))
        tables = np.zeros((2, 3, 2), dtype=np.uint8)
        nominal = np.zeros((2, 2, 2))
        with patch.object(evaluation, "public_corpus", return_value=(Corpus(), None, None)):
            evaluation.pendulum(tables, encoding, "heldout", nominal)
        self.assertEqual(simulator.seeds, list(reset_seeds("heldout")) * 2)

    def test_evaluator_rejects_modified_frozen_policies(self):
        case = Case("branching", "development", 1100, 8)
        dataset = controlled("branching", case.seed, 0.0, 0.5, 256)
        fit = fit_offline(case.family, dataset, case.seed)
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            hashes = freeze_case(root, case, fit, dataset.identity)
            path = root / case.key / "policies.npz"
            with path.open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Frozen artifact mismatch"):
                evaluate_case(root, case.key, hashes, case.split)


if __name__ == "__main__":
    unittest.main()
