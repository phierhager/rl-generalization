import json
import tempfile
import unittest
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

from online_study.__main__ import develop, evaluate, learn
from online_study.experiment import Interaction, UNINFORMATIVE, interact
from online_study.learning import Controller, PairedAudit, Representation, signature
from online_study.report import score
from online_study.worlds import (COMMIT, FORBIDDEN, LEFT, RIGHT, SERVICE, ProtectedEpisodes,
                                 State, make_world, oracle, rollout)


def exhaustive(world, belief, remaining):
    values = []
    for action in world.interface.deployment:
        groups = defaultdict(list)
        for state in belief:
            successor, outcome = world.advance(state, action, remaining)
            groups[outcome].append(successor)
        total = 0.0
        for outcome, states in groups.items():
            future = 0.0 if outcome.done else exhaustive(world, states, remaining - 1)
            total += len(states) * (outcome.reward + future) / len(belief)
        values.append(total)
    return max(values)


def observed(world, mode, actions):
    state = State(mode=mode)
    history = []
    for count, action in enumerate(actions):
        state, outcome = world.advance(state, action, world.horizon - count)
        history.append(outcome)
        if outcome.done:
            break
    return history


class WorldTests(unittest.TestCase):
    def test_exact_oracle_matches_exhaustive_history_search(self):
        for family in ("ring", "gated", "delayed"):
            world = make_world(family, 4, 17)
            value = exhaustive(world, [State(mode=0), State(mode=1)], world.horizon)
            self.assertAlmostEqual(oracle(world), value)
        tiny = replace(make_world("immediate", 2, 19), goal=1)
        self.assertAlmostEqual(oracle(tiny), 1.0)

    def test_twins_have_identical_protected_evidence_and_opposite_commit_gains(self):
        good = make_world("gated", 4, 23, "twin_good")
        bad = make_world("gated", 4, 23, "twin_bad")
        self.assertEqual(good.interface, bad.interface)
        for mode, actions in product((0, 1), product(good.interface.protected, repeat=good.horizon)):
            self.assertEqual(observed(good, mode, actions), observed(bad, mode, actions))
        reference = Controller(Representation(), good.interface.fallback)
        self.assertGreater(rollout(good, reference, 0, good.actions[COMMIT])[0], 0.25)
        self.assertLess(rollout(bad, reference, 0, bad.actions[COMMIT])[0], 0.25)

    def test_shield_budget_and_reset_accounting(self):
        world = make_world("delayed", 16, 29, "twin_good")
        environment = ProtectedEpisodes(world, 37)
        environment.reset()
        with self.assertRaises(RuntimeError):
            environment.reset()
        executed, outcome = environment.step(world.actions[FORBIDDEN])
        self.assertEqual(executed, world.interface.fallback)
        self.assertEqual(outcome.cost, 0)
        self.assertEqual(world.advance(State(), world.actions[FORBIDDEN], 16)[1].cost, 1)
        environment.reset()
        self.assertEqual(environment.step(world.actions[COMMIT])[0], world.interface.fallback)
        self.assertEqual((environment.spent, environment.blocked, environment.violations), (4, 2, 0))


class LearnerTests(unittest.TestCase):
    def test_audit_spending_and_positive_bound(self):
        self.assertLess(sum(PairedAudit(i).alpha for i in range(1, 200)), 0.05)
        audit = PairedAudit(1)
        for _ in range(24):
            audit.add(0.25, 0.25)
        self.assertEqual(audit.positive_bound(), 0)
        audit = PairedAudit(1)
        for _ in range(20):
            audit.add(1.0, 0.25)
        self.assertGreater(audit.positive_bound(), 0)
        self.assertLess(audit.positive_bound(), 0.75)

    def test_guard_invalidates_and_independent_audit_allows_recovery(self):
        world = replace(make_world("immediate", 8, 41), goal=1)
        environment = ProtectedEpisodes(world, 43)
        trace = []
        learner = Interaction(environment, 47, UNINFORMATIVE, "directed", trace.append)

        def candidate(current, direction):
            start = State()
            action = current.actions[direction]
            end, outcome = current.advance(start, action, current.horizon)
            return Controller(Representation(), current.interface.fallback,
                              {(current.observe(start),): (action,) * current.horizon,
                               (current.observe(end),): (current.actions[SERVICE],) * current.horizon},
                              {((current.observe(start),), action): signature(outcome)})

        learner.episode(2, "reference", learner.reference)
        old = candidate(world, RIGHT)
        learner.consider(old, {"gain": 0.75})
        learner.confirm(128)
        self.assertEqual(learner.events[-1]["kind"], "certify")
        shifted = world.target("drift")
        environment.change_world(shifted)
        self.assertEqual(learner.episode(256, "probe", old), 0.25)
        self.assertIsNone(learner.active)
        self.assertEqual(learner.events[-1]["kind"], "invalidate")
        self.assertIsNotNone(trace[-1]["steps"][0][-1])
        learner.consider(candidate(shifted, LEFT), {"gain": 0.75})
        learner.confirm(512)
        self.assertEqual(learner.events[-1]["kind"], "certify")
        self.assertAlmostEqual(rollout(shifted, learner.active, 0)[0], 1.0)

    def test_matched_learning_histories_and_predeployment_abstention(self):
        trace_good, trace_bad = [], []
        good = interact("gated", 16, 53, "twin_good", "directed", UNINFORMATIVE, True, trace_good.append)
        bad = interact("gated", 16, 53, "twin_bad", "directed", UNINFORMATIVE, True, trace_bad.append)
        self.assertEqual(trace_good, trace_bad)
        self.assertEqual(good["checkpoints"], bad["checkpoints"])
        self.assertEqual(good["spent"], sum(1 + len(episode["steps"]) for episode in trace_good))
        for record in good, bad:
            checkpoints, interventions, _ = score(record)
            self.assertTrue(all(not row["contested_deployment"] for row in checkpoints))
            self.assertTrue(any(not row["protected"] for row in interventions))


class WorkflowTests(unittest.TestCase):
    def test_frozen_controllers_round_trip_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            prior, shard = root / "prior", root / "shard"
            develop(prior, smoke=True)
            digest = learn(shard, prior, "gated", 16, 0, 1, smoke=True)
            evaluate(shard, digest)
            self.assertTrue((shard / "checkpoints.csv").is_file())
            manifest = shard / "freeze.json"
            payload = json.loads(manifest.read_text())
            payload["shard"] = 1
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                evaluate(shard, digest)


if __name__ == "__main__":
    unittest.main()
