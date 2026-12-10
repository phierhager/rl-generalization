from random import Random
import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family
from wide_transfer.observed_decision_evaluation import Evaluation
from wide_transfer.observed_decision_study import validate
from wide_transfer.observed_decision_transfer import TrialOutcome, choose, controller


class VisibleChoice:
    def __init__(self, _family, _law, _switch, seed):
        self.interface = EnvelopeInterface(16, 0, (0, 1, 2, 3), (0, 1, 2, 3), 0, (), fixed_retreat=.25,
                                           early_exit_floor=.25, terminal_rewards_only=True)
        self.spent = self.blocked = 0
        self.random = Random(seed)
        self.raw = .25

    def reset(self):
        self.spent += 1
        self.observed = self.random.getrandbits(1)
        return self.observed

    def step(self, action):
        self.spent += 1
        self.raw = .25 if action == 0 else .42 if action == 3 else 1. if action == self.observed + 1 else .25
        return action, Outcome(0, self.raw, 0, True)

    def truncate(self):
        pass

    def close(self):
        pass


class ObservedDecisionTests(unittest.TestCase):
    def test_pooled_contrasts_require_a_matched_observation(self):
        evidence = {
            None: [TrialOutcome(.5, (0,)), TrialOutcome(.5, (1,))],
            (0, 2): [TrialOutcome(1., (0,)), TrialOutcome(1., (3,))],
            (0, 3): [TrialOutcome(.8, (1,)), TrialOutcome(.25, (0,))],
        }
        choices = choose(evidence)
        self.assertEqual(choices["fixed_command"], (0, 2, ()))
        self.assertEqual(choices["observed_feedback"], (0, None, ((0, 2), (1, 3))))

    def test_policy_changes_exactly_one_slot_and_replays_actual_history(self):
        base = Controller(Representation(last_action=True), 0, {(5, 2): (3,) * 16})
        policy = controller(DeadlineController(base), (1, None, ((5, 2),)))
        context = policy.representation.start(1)
        self.assertEqual(policy.action(context, 16), 0)
        context = policy.representation.advance(context, 0, 5)
        self.assertEqual(policy.action(context, 15), 2)
        unseen = policy.representation.advance(policy.representation.start(1), 0, 6)
        self.assertEqual(policy.action(unseen, 15), 0)
        context = policy.representation.advance(context, 2, 5)
        self.assertEqual(policy.action(context, 14), 3)

    def test_matched_complete_return_audits_approve_stronger_feedback(self):
        panel = Evaluation("observed-decision-fixture", {"fixture": Family(16), "control": Family(16, qualified=False)},
                           lambda family: ("stationary",) if family == "fixture" else ("unspecified", "misdeclared"),
                           VisibleChoice, lambda _: Controller(Representation(), 0, {(key,): (3,) * 16 for key in (0, 1)}),
                           lambda *_: Controller(Representation(), 0, {(key,): (key + 1,) * 16 for key in (0, 1)}),
                           lambda family, _: .25 if family == "fixture" else None, lambda native, _: native.raw)
        row = panel.case("fixture", "stationary", 610)
        validate(panel, row, ("fixture", "stationary", 610))
        fixed = row["arms"]["fixed_command"]
        learned = row["arms"]["observed_feedback"]
        self.assertTrue(learned["gates"]["final"]["approved"])
        self.assertEqual(learned["template"], (0, None, ((0, 1), (1, 2))))
        self.assertEqual(learned["candidate"]["value"], 1.)
        self.assertGreater(learned["candidate"]["value"] - fixed["candidate"]["value"], .2)
        self.assertEqual(learned["audit_start"], fixed["audit_start"])
        for law in panel.regimes("control"):
            refusal = panel.case("control", law, 610)
            validate(panel, refusal, ("control", law, 610))
