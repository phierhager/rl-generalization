"""Discover productive paths by replaying protected observation histories."""

from collections import Counter
from functools import lru_cache
from random import Random

from online_event import EventWorld, PhasePlan, audit, plans
from online_motif.study import FAMILIES, HORIZONS, archive
from online_screening import return_screen
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import Controller, signature
from online_study.worlds import ProtectedEpisodes, make_world


SEEDS = range(141000, 141256)
SMOKE_SEEDS = range(151000, 151001)
REGIMES = ("stationary", "response_change")
METHODS = ("directed", "short_episodes", "replay")


@lru_cache(maxsize=4)
def early_changes(family, horizon):
    rng = Random(f"replay-change-strata:{family}:{horizon}")
    return frozenset(rng.sample(list(SEEDS), len(SEEDS) // 2))


def task(family, horizon, seed, regime):
    base = make_world(family, horizon, seed)
    if regime == "stationary":
        return base
    return EventWorld(base, 1 if seed in early_changes(family, horizon) else 3)


def context(anchor, tape, deliveries):
    if not tape:
        return (anchor,)
    opening, first_outcome = tape[0]
    action, outcome = tape[-1]
    previous_observation = tape[-2][1][0] if len(tape) > 1 else anchor
    return (anchor, opening, first_outcome[0], outcome[0], action, previous_observation, min(deliveries, 2))


class PrefixArchive:
    def __init__(self, actions, rng):
        self.actions = actions
        self.rng = rng
        self.opening_counts = {action: Counter() for action in actions}
        self.paths = {}
        self.visits = Counter()
        self.replays = 0
        self.verified = 0

    def opening(self):
        fewest = min(column.total() for column in self.opening_counts.values())
        if fewest < 2 or self.rng.random() < 0.15:
            return self.rng.choice([action for action in self.actions if self.opening_counts[action].total() == fewest])

        def distinguish(action):
            counts = self.opening_counts[action]
            return 1 - sum((count / counts.total()) ** 2 for count in counts.values())

        return max(self.actions, key=distinguish)

    def remember(self, landmark, tape):
        known = self.paths.get(landmark)
        if known is None or len(tape) < len(known):
            self.paths[landmark] = tuple(tape)

    def route(self, anchor, opening, available):
        matches = ((key, path, action) for key, path in self.paths.items()
                   if key[0] == anchor and path and path[0] == opening and len(path) + 2 <= available
                   for action in self.actions)
        _, prefix, branch = min(matches,
                                key=lambda item: (1 + self.visits[item[0], item[2]]) * (1 + 0.12 * len(item[1])),
                                default=(None, (opening,), None))
        return prefix, branch

    def explore(self, learner, budget, replay):
        environment = learner.environment
        horizon = environment.interface.horizon
        start = environment.spent
        anchor = environment.reset()
        steps = []
        tape = []
        deliveries = 0
        if environment.spent < budget:
            action = self.opening()
            executed, outcome = environment.step(action)
            self.visits[(anchor,), action] += 1
            self.opening_counts[action][outcome.observation] += 1
            tape.append((executed, signature(outcome)))
            steps.append((horizon, executed, outcome))
            deliveries += outcome.reward > 0
            if not outcome.done:
                self.remember(context(anchor, tape, deliveries), tape)
                prefix, branch = (tape[0],), None
                if replay:
                    prefix, branch = self.route(anchor, tape[0], min(budget - start, horizon + 1))
                self.follow(environment, anchor, horizon, budget, prefix, branch, steps, tape, deliveries)
        environment.truncate()
        learner.learner.learn(anchor, steps)
        learner.trace(dict(role="probe", observation=anchor, start_budget=start,
                           steps=[(action, action, result, None) for _, action, result in steps]))

    def follow(self, environment, anchor, horizon, budget, prefix, branch, steps, tape, deliveries):
        intact = True
        if len(prefix) > 1:
            self.replays += 1
        for index in range(1, min(horizon, max(16, len(prefix) + 8))):
            if environment.spent >= budget:
                break
            landmark = context(anchor, tape, deliveries)
            if intact and index < len(prefix):
                action = prefix[index][0]
            elif intact and index == len(prefix) and branch is not None:
                action = branch
                self.verified += len(prefix) > 1
            else:
                least = min(self.visits[landmark, token] for token in self.actions)
                action = self.rng.choice([token for token in self.actions if self.visits[landmark, token] == least])
            self.visits[landmark, action] += 1
            executed, outcome = environment.step(action)
            observation = executed, signature(outcome)
            if intact and index < len(prefix) and observation != prefix[index]:
                intact = False
            tape.append(observation)
            steps.append((horizon - index, executed, outcome))
            deliveries += outcome.reward > 0
            if outcome.done:
                break
            self.remember(context(anchor, tape, deliveries), tape)


def candidate_bank(learner, episodes, interface):
    nominal, forecast = learner.propose()
    reference = learner.learner.reference
    comparison = [("ordinary", nominal, forecast["gain"] + reference)]
    pooled, estimate = archive(episodes, interface, reference)
    if pooled is not None:
        comparison.append(("pooled", PhasePlan(interface.fallback, pooled, ()), estimate))
        phased, score, _ = plans(episodes, interface, reference)
        phases = dict(phased.by_phase)
        opening = previous = phases.get(0, phased.pooled)
        changes = []
        for phase, motif in phased.by_phase:
            if phase and motif != previous:
                changes.append((phase, motif))
                previous = motif
        comparison.append(("phased", PhasePlan(phased.fallback, opening, tuple(changes)), score))
    policies, records, seen = {}, {}, set()
    for kind, candidate, estimate in sorted(comparison, key=lambda row: -row[2]):
        data = candidate.record()
        digest = identifier(data)
        if digest in seen:
            continue
        seen.add(digest)
        policies[kind] = candidate
        records[kind] = dict(data=data, sha=digest, forecast=estimate)
    return policies, records


def learn(world, seed_label, method, smoke):
    budget, screening, confirmation = (256, 288, 512) if smoke else (2048, 768, 2048)
    environment = ProtectedEpisodes(world, f"probe:{seed_label}")
    episodes = []
    learner = Interaction(environment, seed_label, UNINFORMATIVE, "directed", episodes.append)
    learner.episode(2, "reference", learner.reference)
    library = PrefixArchive(learner.active_actions, learner.rng)
    if method == "directed":
        learner.probe(budget)
    else:
        while environment.spent < budget:
            library.explore(learner, budget, replay=method == "replay")
    policies, records = candidate_bank(learner, episodes, environment.interface)
    frozen = identifier(records)
    screen = return_screen(policies, world, f"screen:{seed_label}", screening)
    allowance = confirmation - screen["spent"]
    trial = audit(policies[screen["selected"]], world, f"confirmation:{seed_label}", allowance)
    first = next((episode["start_budget"] + t + 2 for episode in episodes if episode["role"] == "probe"
                  for t, (_, _, outcome, _) in enumerate(episode["steps"]) if outcome.reward > 0), None)
    return dict(bank=records, bank_sha=frozen, screen=screen, audit=trial, confirmation_allowance=allowance,
                probes=environment.spent, violations=environment.violations,
                replays=library.replays, verified_prefixes=library.verified, first_delivery=first,
                deliveries=sum(outcome.reward > 0 for episode in episodes if episode["role"] == "probe"
                               for _, _, outcome, _ in episode["steps"]))


def freeze_case(family, horizon, seed, regime, smoke):
    world = task(family, horizon, seed, regime)
    root = f"protected-replay:{family}:{horizon}:{seed}"
    arms = {method: learn(world, root, method, smoke) for method in METHODS}
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, arms=arms)


def restore(name, data, horizon):
    if identifier(data["data"]) != data["sha"]:
        raise ValueError("frozen candidate hash mismatch")
    return Controller.restore(data["data"], horizon) if name == "ordinary" else PhasePlan.restore(data["data"])
