import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.core import Trial, episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes, observed_changes, observed_scope
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import Family
from wide_transfer.fixed_disagreement_audit import record
from wide_transfer.guarded_evaluation import Evaluation, QUALIFIED_LAWS
from wide_transfer.guarded_study import validate
from wide_transfer.guarded_transfer import ARMS, run
from wide_transfer.triggered_audit_transfer import first_disagreement_gate


class WithinEpisodeChange:
    def __init__(self, edited):
        self.edited = edited
        self.interface = EnvelopeInterface(6, 0, (0, 1, 2), (0, 1, 2), 0, (), fixed_retreat=.25,
                                           early_exit_floor=.25, terminal_rewards_only=True)
        self.spent = self.blocked = 0

    def reset(self):
        self.spent += 1
        self.age = self.changes = 0
        self.raw = 0.
        return 0

    def read(self):
        return 8 if self.edited and self.age >= 1 else 7

    def step(self, action):
        self.spent += 1
        self.age += 1
        self.changes += int(action == 2)
        unsafe = self.edited and self.age == 3 and action == 2
        done = self.age == 5 or unsafe or action == 0
        if done:
            self.raw = .25 if action == 0 else 0. if unsafe else .5 + .225 * self.changes
        return action, Outcome(0, max(.25, self.raw) if done else 0., 0, done)

    def truncate(self):
        pass


class CalendarChange:
    def __init__(self, change):
        self.change = change
        self.interface = EnvelopeInterface(14, 0, (0, 1, 2, 3), (0, 1, 2, 3), 0, (), fixed_retreat=.25,
                                           early_exit_floor=.25, terminal_rewards_only=True)
        self.spent = self.blocked = 0

    def reset(self):
        self.spent += 1
        self.age, self.raw, self.bonus = 0, 0., 0.
        return 0

    def read_before_action(self):
        return int(self.spent >= self.change)

    def step(self, action):
        changed = self.read_before_action()
        self.spent += 1
        self.age += 1
        unsafe = changed and action == 2
        if (not changed and action == 2) or (changed and action == 3):
            self.bonus += .16
        done = action == 0 or unsafe or self.age == 13
        if done:
            self.raw = .25 if action == 0 else 0. if unsafe else min(1., .4 + self.bonus)
        return action, Outcome(0, max(.25, self.raw) if done else 0., 0, done)

    def truncate(self):
        pass

    def close(self):
        pass


class DecisionGuardTest(unittest.TestCase):
    def test_scope_uses_distinct_protected_repeats_and_rejects_a_raw_loss(self):
        samples = [([(3, 1, 7), (3, 1, 7), (2, 2, 7), (1, 3, None)], .8),
                   ([(2, 2, 7), (1, 3, None)], .8), ([(3, 1, 8)], .8),
                   ([(3, 1, 8)], .1), ([(3, 1, 8)], .8)]
        self.assertEqual(observed_scope(samples, .25, 2), {(2, 2): frozenset({7})})

    def test_late_scope_failure_switches_to_the_reference_continuation(self):
        reference = Controller(Representation(), 9, {(0,): (0, 0, 0, 0)})
        proposal = Controller(Representation(), 9, {(0,): (3, 2, 0, 1)})
        scope = {(4, 1): (7,), (2, 2): (7,), (1, 3): (7,)}
        outcomes = [(0, 7), (0, 8), (0, 7), (0, 7)]
        records = []
        for repeated in (False, True):
            policy = DecisionGuard(reference, proposal, 4, scope, repeated)
            state = policy.start((0, 7))
            actions = []
            for remaining, result in zip(range(4, 0, -1), outcomes, strict=True):
                action = policy.action(state, remaining)
                actions.append(action)
                state = policy.advance(state, action, result)
            records.append(actions)
        self.assertEqual(records, [[1, 0, 2, 3], [1, 0, 0, 0]])

    def test_first_disagreement_uses_the_recorded_reading_without_simulator_access(self):
        reference = Controller(Representation(), 9, {(0,): (0, 0)})
        proposal = Controller(Representation(), 9, {(0,): (2, 0)})
        policy = DecisionGuard(reference, proposal, 2, {(1, 2): (7,)}, True)
        same = Trial(0, (0, 7), [(2, 0, Outcome((0, 8), 0., 0, False)), (1, 0, Outcome((0, 8), .4, 0, True))], .4, None)
        different = Trial(0, (0, 7), [(2, 0, Outcome((0, 7), 0., 0, False)), (1, 0, Outcome((0, 7), .4, 0, True))], .4, None)
        self.assertFalse(changed_decision(same, policy))
        self.assertTrue(changed_decision(different, policy))

    def test_completed_audit_certifies_only_the_policy_with_valid_later_evidence(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 6})
        proposal = Controller(Representation(), 0, {(0,): (1, 1, 1, 2, 1, 2)})
        native = WithinEpisodeChange(False)
        protected = EvidenceEpisodes(native, native.read)
        observational = DecisionGuard(proposal, proposal, 6, {}, False)
        scopes = []
        for _ in range(4):
            trial = episode(protected, 100, observational)
            scopes.append((observed_changes(trial, reference), native.raw))
        scope = observed_scope(scopes, .25, 2)
        self.assertEqual(scope, {(6, 2): frozenset({7}), (4, 2): frozenset({7})})
        b = DecisionGuard(reference, reference, 6, {}, False)
        for repeated in (False, True):
            native = WithinEpisodeChange(True)
            world = EvidenceEpisodes(native, native.read)
            guarded = DecisionGuard(reference, proposal, 6, scope, repeated)
            log = record(world, b, guarded, 384, 384 * 7, "guarded-evidence", .25, scored_return=lambda _: native.raw)
            self.assertEqual(first_disagreement_gate(log, .25)["approved"], repeated)

    def test_matched_runs_audit_the_guard_then_repair_and_recertify(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})

        def learn(change, arm):
            native = CalendarChange(change)
            return run(native, reference, "calendar-scope-fixture", .25, arm, lambda _: native.raw)

        stationary = learn(100000, ARMS[0])
        change = stationary["live_times"][0] - 9
        first, repeated = (learn(change, arm) for arm in ARMS)
        self.assertEqual(first["selected"], repeated["selected"])
        self.assertTrue(first["initial_proof"]["approved"] and repeated["initial_proof"]["approved"])
        self.assertTrue(first["live_losses"])
        self.assertFalse(repeated["live_losses"])
        self.assertTrue(any(changed > 0 for _, _, _, changed, _ in repeated["scope_exits"]))
        self.assertTrue(first["repair"]["approved"] and repeated["repair"]["approved"])
        self.assertEqual(repeated["repair"]["proof"]["scope_episodes"], 16)

    def test_validation_rejects_gain_accounting_at_full_availability(self):
        def construct(_family, regime, switch, _seed):
            return CalendarChange(100000 if regime == "stationary" else switch)

        def choose(command):
            actions = (command,) * 3 + (1,) * 10 + (0,)
            return Controller(Representation(), 0, {(0,): actions[::-1]})

        panel = Evaluation("guarded-fixture", {"fixture": Family(14)}, lambda _: QUALIFIED_LAWS, construct,
                           lambda _: choose(1), lambda _world, law: choose(2 if law == "stationary" else 3),
                           lambda _family, _regime: .25, lambda world, _: world.raw, lambda _family, _regime: 1.)
        identity = "fixture", "dynamics", 1
        row = panel.case(*identity)
        validate(panel, row, identity)
        cells = panel.aggregate(*identity[:2], [row])
        self.assertEqual(len(cells), 4)
        final = row["arms"][ARMS[1]]["scores"]["final"]
        self.assertTrue(final["active"])
        final["offered_value"] = final["guarded"]["value"]
        with self.assertRaisesRegex(ValueError, "offered mixture"):
            validate(panel, row, identity)
