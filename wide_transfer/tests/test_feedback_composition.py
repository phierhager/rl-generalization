import unittest
from types import SimpleNamespace

from online_study.worlds import Outcome
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import ARMS, RESERVE, collect, compile_program, select
from wide_transfer.feedback_composition_evaluation import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.feedback_composition_guard import feedback_used, guarded_policy, qualify
from wide_transfer.feedback_composition_study import matrix, roster
from wide_transfer.repair_admission import RepairWindow
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.tests.test_event_timed_repair import DelayedPayout, Reference
from wide_transfer.transport_learner import CheckedTrials


class TwoFeedbackWindows(DelayedPayout):
    def __init__(self, hazardous=False):
        super().__init__()
        self.hazardous, self.challenged = hazardous, False

    def reset(self):
        super().reset()
        self.a, self.b, self.raw = False, False, .25
        self.first, self.second = 8 + self.resets % 2, 12 + self.resets % 2
        return 1

    def step(self, action):
        self.spent += 1
        if action == self.interface.fallback:
            self.raw = .25
            return action, Outcome(1, .25, 1, True)
        if self.age == self.first and action == 2:
            self.a = True
        if self.age == self.second and action == 1:
            self.b = True
        self.age += 1
        reading = 2 if self.age == self.first else 3 if self.age == self.second else 1
        if self.age < 18:
            return action, Outcome(reading, 0., 1, False)
        self.raw = .10 if self.hazardous and self.challenged and self.a and self.b else .25 + .30 * self.a + .34 * self.b
        return action, Outcome(reading, max(.25, self.raw), 1, True)


class FeedbackCompositionTests(unittest.TestCase):
    def setUp(self):
        self.reference = DeadlineController(Reference())
        self.program = ((0, 1, ()),), None

    def fit(self, world):
        meter = RepairWindow(CheckedTrials(world), world.interface.horizon + 1)
        evidence = collect(meter, self.reference, self.program, 'two-windows', .25, lambda trial: world.raw)
        self.assertLessEqual(evidence['interactions'], RESERVE * (world.interface.horizon + 1))
        return evidence

    def test_two_observed_cues_select_the_expected_joint_feedback(self):
        world = TwoFeedbackWindows()
        evidence = self.fit(world)
        self.assertEqual(evidence['cues'], (2, 3))
        self.assertEqual(set(evidence['corrections']), {(2, 2), (3, 1)})
        for index, payoff in enumerate((.59, .89)):
            selected = select(self.program, evidence, ARMS[index], .25)
            controller = compile_program(self.reference, selected, world.interface.horizon)
            trial = episode(CheckedTrials(world), world.spent + 20, controller)
            self.assertAlmostEqual(trial.returned, payoff)

    def test_composition_requires_safe_outcomes_under_the_same_challenge(self):
        world = TwoFeedbackWindows(hazardous=True)
        evidence = self.fit(world)
        self.assertTrue(all(value < .25 for value in evidence['challenge'][1]))
        single = select(self.program, evidence, ARMS[0], .25)
        self.assertEqual(select(self.program, evidence, ARMS[1], .25), single)
        self.assertFalse(world.challenged)

    def test_full_audit_releases_two_scoped_changes(self):
        world = TwoFeedbackWindows()
        evidence = self.fit(world)
        candidate = select(self.program, evidence, ARMS[1], .25)
        augmented = EvidenceEpisodes(world, world.read)
        lease, _, proof, _ = qualify(CheckedTrials(world), augmented, self.reference, candidate, 384, 'composed',
                                      .25, lambda trial: world.raw)
        self.assertTrue(proof['approved'])
        policy = guarded_policy(self.reference, lease, world.interface.horizon)
        trial = episode(CheckedTrials(augmented), world.spent + 20, policy)
        self.assertAlmostEqual(trial.returned, .89)
        self.assertEqual(feedback_used(policy, trial), (2, False, False))

    def test_workflow_partitions_every_declared_draw(self):
        families = {name: SimpleNamespace(qualified=name != 'refused') for name in ('native', 'continuous', 'latent', 'refused')}
        shards = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in families.items()}

        def regimes(family):
            return ('unspecified', 'misdeclared') if family == 'refused' else LAWS

        panel = SimpleNamespace(families=families, regimes=regimes, controls=2)
        design = SimpleNamespace(PANEL=panel, SHARDS=shards, DRAWS=DRAWS, ENGINEERING=ENGINEERING,
                                 lock=lambda: 'fixture', regimes=regimes)
        jobs = matrix(design)['include']
        self.assertEqual(len(jobs), 152)
        for family, spec in families.items():
            law = 'dynamics' if spec.qualified else 'unspecified'
            draws = [draw for job in jobs if job['family'] == family
                     for _, regime, draw in roster(design, family, job['shard']) if regime == law]
            self.assertEqual(sorted(draws), list(DRAWS))
