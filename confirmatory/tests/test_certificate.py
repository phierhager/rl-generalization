import unittest
from types import SimpleNamespace

import numpy as np

from confirmatory.benchmarks import controlled, reset_seeds
from confirmatory.calibration import FEATURES
from confirmatory.certificate import Audit, ErrorBudget, paired_derivatives, projection, split_audit
from confirmatory.certificate_calibration import budget_predictor_factory
from confirmatory.learner import Model, expected_returns
from confirmatory.study import cases


class CertificateTests(unittest.TestCase):
    def setUp(self):
        transition = np.array([[[0.8, 0.2], [0.55, 0.45]], [[0.0, 1.0], [0.0, 1.0]]])
        reward = np.array([[0.2, 0.4], [0.0, 0.0]])
        self.nominal = Model(transition, reward)
        self.terminal = np.array([0.0, 1.0])
        self.initial = np.array([1.0, 0.0])
        self.baseline = np.zeros((4, 2), dtype=np.uint8)
        self.candidate = self.baseline.copy()
        self.candidate[1::2, 0] = 1

    def test_derivative_checks_a_shared_model_change(self):
        tables = np.stack((self.baseline, self.candidate))
        nominal, reward_weights, transition_weights = paired_derivatives(
            self.nominal, tables, self.terminal, self.initial
        )
        transition_delta = np.zeros_like(self.nominal.transitions)
        transition_delta[0, 0] = [-0.2, 0.2]
        reward_delta = np.array([[0.1, 0.0], [0.0, 0.0]])
        wanted = projection(reward_weights, transition_weights, reward_delta, transition_delta)[0]
        epsilon = 1e-5
        shifted = Model(self.nominal.transitions + epsilon * transition_delta,
                        self.nominal.rewards + epsilon * reward_delta)
        values = expected_returns((shifted,), tables, self.terminal, self.initial)[0]
        self.assertAlmostEqual((values[1] - values[0] - nominal[0]) / epsilon, wanted, places=5)

    def test_finite_model_error_budget_includes_nonlinear_effects(self):
        changed = self.nominal.transitions.copy()
        changed[0] = [[0.65, 0.35], [0.75, 0.25]]
        other = Model(changed, self.nominal.rewards)
        fit = SimpleNamespace(nominal=self.nominal, joint=(self.nominal, other), initial=self.initial,
                              terminal=self.terminal)
        tables = np.stack((self.baseline, self.candidate))
        points = expected_returns(fit.joint, tables, self.terminal, self.initial)
        gaps = points[:, 1] - points[:, 0]
        score = ErrorBudget(fit, None).score(tables, self.baseline)
        self.assertEqual(score[0]["error_budget"], 0.0)
        self.assertGreater(score[1]["remainder_max"], 0.0)
        self.assertGreaterEqual(score[1]["error_budget"], abs(gaps[1] - gaps[0]))

    def test_audit_and_previous_cycles_keep_separate_data(self):
        dataset = controlled("continuous", 81000, 0.0, 0.5, 256)
        fitting, audit = split_audit(dataset.log, "continuous", 81000)
        self.assertFalse(set(fitting.episodes) & set(audit.episodes))
        self.assertGreater(len(audit.actions), 0)
        self.assertEqual(len(fitting.actions) + len(audit.actions), 256)
        old = {case.seed for case in cases("full", "heldout", ("branching",))}
        new = {case.seed for case in cases("certificate", "heldout", ("branching",))}
        self.assertFalse(old & new)
        self.assertFalse(set(reset_seeds("heldout")) & set(reset_seeds("heldout", "certificate")))
        centered = {case.seed for case in cases("audit-center", "heldout", ("branching",))}
        self.assertFalse(centered & (old | new))
        self.assertFalse(set(reset_seeds("heldout", "certificate")) & set(reset_seeds("heldout", "audit-center")))

    def test_center_uses_paired_nonlinear_audit_gain(self):
        delta = np.zeros_like(self.nominal.transitions)
        delta[0, 0] = [-0.15, 0.15]
        audit = Audit(np.zeros_like(self.nominal.rewards), delta, np.zeros_like(self.nominal.rewards),
                      np.zeros_like(self.nominal.rewards))
        fit = SimpleNamespace(nominal=self.nominal, joint=(self.nominal,), initial=self.initial,
                              terminal=self.terminal)
        audited = Model(self.nominal.transitions + delta, self.nominal.rewards)
        tables = np.stack((self.baseline, self.candidate))
        values = expected_returns((self.nominal, audited), tables, fit.terminal, fit.initial)
        score = ErrorBudget(fit, audit, center_audit=True).score(tables[1:], self.baseline)[0]
        self.assertAlmostEqual(score["audit_center_gain"], np.mean(values[:, 1] - values[:, 0]))
        self.assertEqual(score["error_budget"], ErrorBudget(fit, audit).score(tables[1:], self.baseline)[0]["error_budget"])

    def test_ratio_predictor_orders_by_gain_and_omits_target_family(self):
        features = {name: 0.2 for names in FEATURES.values() for name in names}
        rows = [dict(features, split="development", family=family, method="audit", generator=generator,
                     dataset_id=f"{family}-{generator}", point_gain=0.1, raw_gain=truth, raw_mass=0.1,
                     error_budget=0.1, coherent_budget=0.08)
                for family, truth in (("branching", -0.8), ("continuous", 0.03), ("pendulum", -0.02))
                for generator in ("model", "value")]
        predict = budget_predictor_factory(rows)
        targets = [dict(rows[0], candidate_id=str(index), split="heldout", point_gain=value)
                   for index, value in enumerate((0.05, 0.2))]
        lower, upper = predict(targets, "branching")
        self.assertGreater(lower["error_budget_risk"], upper["error_budget_risk"])
        self.assertEqual(upper["error_budget_calibration_draws"], 4.0)
        self.assertEqual(upper["error_budget_other_generator_calibration_draws"], 2.0)


if __name__ == "__main__":
    unittest.main()
