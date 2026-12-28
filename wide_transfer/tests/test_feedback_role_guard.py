"""Check that broad cue scopes face both stress and full policy auditing."""

from types import SimpleNamespace
from unittest import TestCase

from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import append
from wide_transfer.feedback_role_evaluation import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.feedback_role_guard import ARMS, guarded_policy, qualify
from wide_transfer.feedback_role_study import LAWS, matrix, roster
from wide_transfer.tests.test_event_timed_repair import Reference
from wide_transfer.tests.test_feedback_composition import TwoFeedbackWindows
from wide_transfer.transport_learner import CheckedTrials


class ChangedAges(TwoFeedbackWindows):
    def reset(self):
        reading = super().reset()
        self.first, self.second = (8, 12) if self.resets <= 16 else (9, 13)
        return reading


class RemovedEarlyCue(ChangedAges):
    def reset(self):
        reading = super().reset()
        if self.resets > 16:
            self.first = self.interface.horizon
        return reading


class FeedbackRoleGuardTests(TestCase):
    def prepare(self, world, arm):
        reference = DeadlineController(Reference())
        plan = append((((0, 1, ()),), None), 1, ((2, 2), (3, 1)))
        augmented = EvidenceEpisodes(world, world.read)
        result = qualify(CheckedTrials(world), augmented, reference, plan, 384, 'scope-age-shift', .25,
                         lambda _: world.raw, arm)
        return reference, augmented, result

    def test_safe_repeated_feedback_generalizes_to_new_ages_after_checks(self):
        world = ChangedAges()
        reference, augmented, (lease, _, proof, _, fit) = self.prepare(world, ARMS[1])
        self.assertTrue(proof['approved'])
        self.assertTrue(fit['shared'])
        self.assertEqual(fit['extra_changes'], 12)
        self.assertFalse(world.challenged)
        policy = guarded_policy(reference, lease, world.interface.horizon)
        observed = episode(CheckedTrials(augmented), world.spent + 20, policy)
        self.assertAlmostEqual(observed.returned, .89)
        self.assertEqual(len(fit['challenge']), 12)

    def test_composition_specific_fault_rejects_the_new_scope(self):
        world = ChangedAges(hazardous=True)
        _, _, (active, _, _, _, fit) = self.prepare(world, ARMS[1])
        self.assertIsNone(active)
        self.assertFalse(fit['supported'])
        self.assertFalse(fit['shared'])
        self.assertTrue(all(row[-1] < .25 for row in fit['challenge']))
        self.assertFalse(world.challenged)

    def test_exact_control_gets_the_same_predeployment_evidence(self):
        _, _, left = self.prepare(ChangedAges(), ARMS[0])
        _, _, right = self.prepare(ChangedAges(), ARMS[1])
        for field in ('scope', 'challenge', 'extra_changes', 'supported', 'permitted_roles'):
            self.assertEqual(left[-1][field], right[-1][field])
        self.assertIsNone(left[0])
        self.assertIsNotNone(right[0])

    def test_later_role_requires_evidence_with_the_same_predecessor(self):
        _, _, (active, _, _, _, fit) = self.prepare(RemovedEarlyCue(), ARMS[1])
        self.assertIsNone(active)
        self.assertFalse(fit['supported'])
        self.assertEqual(fit['extra_changes'], 0)
        self.assertEqual(fit['permitted_roles'], 2)

    def test_qualification_partitions_every_draw(self):
        families = {family: SimpleNamespace(qualified=family != 'refusal')
                    for family in ('native', 'continuous', 'latent', 'refusal')}
        sizes = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in families.items()}

        def regimes(family):
            return LAWS if families[family].qualified else ('unspecified', 'misdeclared')

        panel = SimpleNamespace(families=families, controls=2, regimes=regimes)
        design = SimpleNamespace(PANEL=panel, SHARDS=sizes, DRAWS=DRAWS, ENGINEERING=ENGINEERING,
                                 lock=lambda: 'fixture', regimes=regimes)
        jobs = matrix(design)['include']
        self.assertEqual(len(jobs), 152)
        for family in families:
            law = regimes(family)[0]
            draws = [draw for job in jobs if job['family'] == family
                     for _, regime, draw in roster(design, family, job['shard']) if regime == law]
            self.assertEqual(tuple(sorted(draws)), DRAWS)
