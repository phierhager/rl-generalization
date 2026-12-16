import unittest

from online_study.learning import Controller, Representation
from wide_transfer.audit_checkpoint_power import PLANNING_EXPOSURE, PLANNING_POWER, assessment_power, conditional_gate_power
from wide_transfer.composition_backoff_evaluation import Evaluation
from wide_transfer.composition_backoff_study import validate
from wide_transfer.composition_backoff_transfer import EARLY_FIRST, MAX_STRESS, MIN_AUDIT_EPISODES, checkpoints
from wide_transfer.envelope_panel import Family
from wide_transfer.tests.test_compose_decisions_transfer import CoupledChoices


class CompositionBackoffTests(unittest.TestCase):
    def test_latest_nominal_stress_cost_preserves_planned_safety_power(self):
        self.assertEqual(EARLY_FIRST - MAX_STRESS, MIN_AUDIT_EPISODES)
        for n in range(MIN_AUDIT_EPISODES, 384):
            inside = conditional_gate_power(n, PLANNING_EXPOSURE, .0025, .05)
            self.assertGreaterEqual(assessment_power(256, 178, PLANNING_EXPOSURE * inside), PLANNING_POWER)
        sampled, final = checkpoints(16, MAX_STRESS)
        self.assertGreaterEqual(sampled, MIN_AUDIT_EPISODES)
        self.assertEqual(final + MAX_STRESS, 384)

    def test_stress_alarm_recovers_the_safe_component_with_independent_evidence(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 16})
        panel = Evaluation("stress-backoff-test", {"fixture": Family(16), "control": Family(16, qualified=False)},
                           lambda f: ("stationary", "dynamics") if f == "fixture" else ("unspecified", "misdeclared"),
                           CoupledChoices, lambda _: reference, lambda *_: reference,
                           lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        benign = panel.case("fixture", "stationary", 421)
        adverse = panel.case("fixture", "dynamics", 421)
        for row in (benign, adverse):
            validate(panel, row, ("fixture", row["regime"], 421))
            self.assertEqual(row["arms"]["composition_only"]["proposed"], row["arms"]["stress_test_backoff"]["proposed"])
        safe = benign["arms"]["stress_test_backoff"]
        self.assertEqual(len(safe["stress_returns"]), MAX_STRESS)
        self.assertFalse(safe["backoff"])
        self.assertTrue(safe["gates"]["final"]["approved"])
        damaged, repaired = (adverse["arms"][arm] for arm in ("composition_only", "stress_test_backoff"))
        self.assertFalse(damaged["gates"]["final"]["approved"])
        self.assertEqual(repaired["stress_returns"], (0.,))
        self.assertTrue(repaired["backoff"])
        self.assertEqual(repaired["template"], repaired["single"])
        self.assertTrue(repaired["gates"]["final"]["approved"])
        self.assertEqual(repaired["gates"]["final"]["audit_episodes"], 383)
        self.assertEqual(repaired["candidate"]["value"], .75)
        self.assertFalse(repaired["paid"])
        for law in panel.regimes("control"):
            validate(panel, panel.case("control", law, 421), ("control", law, 421))
