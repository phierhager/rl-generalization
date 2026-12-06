"""Test whether coordinating feedback across actuators improves proposals."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.transport_development import open_world
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("ball_in_cup", "pendulum")
ARMS = ("typed", "random_mix", "adaptive_mix")
DRAWS = range(780000, 780016)


class MixedFeedback:
    representation = Representation()

    def __init__(self, weights, interface):
        self.weights = np.asarray(weights)
        self.pairs = interface.feedback_pairs
        self.fallback = interface.fallback
        self.bits = range(interface.features)
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining == 1:
            return self.fallback
        signs = 2 * np.asarray([(context[0] >> index) & 1 for index in self.bits]) - 1
        controls = self.weights[:, :-1] @ signs + self.weights[:, -1]
        axis = int(np.abs(controls).argmax())
        return self.pairs[axis][int(controls[axis] > 0)]


def signature(weights):
    return tuple(tuple(row) for row in weights)


def from_feedback(interface, rule):
    weights = [[0] * (interface.features + 1) for _ in interface.feedback_pairs]
    for axis, pair in enumerate(interface.feedback_pairs):
        if (rule.lower, rule.upper) == pair:
            weights[axis][rule.feature] = 1
            return signature(weights)
        if (rule.upper, rule.lower) == pair:
            weights[axis][rule.feature] = -1
            return signature(weights)
    raise ValueError("a feedback rule must use one of the declared actuator pairs")


def random_policy(interface, generator):
    weights = [[0] * (interface.features + 1) for _ in interface.feedback_pairs]
    for row in weights:
        for field in generator.sample(range(len(row)), k=2):
            row[field] = generator.choice((-1, 1))
    return signature(weights)


def mutate(weights, generator):
    changed = [list(row) for row in weights]
    row = generator.choice(changed)
    field = generator.randrange(len(row))
    row[field] = max(-2, min(2, row[field] + generator.choice((-1, 1))))
    return signature(changed)


def search(world, model, seed, adaptive):
    interface = world.interface
    generator = Random(seed)
    sampled = defaultdict(list)
    for rule, returns in model.uses.items():
        sampled[from_feedback(interface, rule)].extend(returns)
    episodes = 0

    def ranking(rule):
        scores = sampled[rule]
        return sum(max(0, score - world.baseline) for score in scores) / (len(scores) + 2)

    while world.spent + interface.horizon + 1 <= BUDGET.fit:
        parent = max(sampled, key=ranking) if sampled else None
        if parent is not None and ranking(parent) > 0 and episodes % 4 == 0:
            proposed = parent
        elif adaptive and parent is not None and ranking(parent) > 0 and generator.random() < 0.75:
            proposed = mutate(parent, generator)
        else:
            proposed = random_policy(interface, generator)
        trial = episode(world, BUDGET.fit, MixedFeedback(proposed, interface))
        sampled[proposed].append(trial.returned)
        physical = trial.trace[:-1] if trial.trace[-1][1] == interface.fallback else trial.trace
        model.explore.replay(replace(trial, trace=physical))
        model.learn(trial)
        episodes += 1
    model.advance(world, BUDGET.fit, effort=0)
    best = max(sampled, key=ranking) if sampled else None
    return MixedFeedback(best, interface) if best is not None and ranking(best) > 0 else None


def environment(family, seed):
    if family == "pendulum":
        return open_world(family, "stationary", 0, seed)
    return EnvelopeEpisodes(family, "stationary", 0, seed)


def case(family, draw, arm):
    seed = f"mixed-feedback:{family}:{draw}"
    world = environment(family, f"training:{seed}")
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        fit_end = BUDGET.fit if arm == "typed" else BUDGET.fit // 2
        fit.advance(world, fit_end, effort=fit_end - world.spent)
        mixed = search(world, fit, seed, arm == "adaptive_mix") if arm != "typed" else None
        candidates = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        if mixed is not None:
            del candidates["partial_pool"]
            candidates["mixed"] = mixed
        training_cost = world.spent
        discovered = any(trial.returned > baseline for trial in fit.trials)
    finally:
        world.close()

    world = environment(family, f"checking:{seed}")
    try:
        key, scores = select(world, candidates, BUDGET.screen)
        candidate = candidates[key]
        proof = audit(world, candidate, reference, BUDGET.initial - training_cost, BUDGET.reference_trials, 1)
    finally:
        world.close()
    world = environment(family, f"test:{seed}")
    try:
        horizon = world.interface.horizon
        value = mean(episode(world, world.spent + horizon + 1, candidate).returned for _ in range(32))
    finally:
        world.close()
    approved = proof["bound"] > 0
    return dict(family=family, draw=draw, arm=arm, discovered=discovered, approved=approved, mixed=key == "mixed",
                screening=mean(scores[key]) if scores[key] else baseline, value=value,
                gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [case(family, draw, arm) for draw in DRAWS[shard::2] for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), discovery=sum(r["discovered"] for r in group),
                            approved=sum(r["approved"] for r in group), mixed=sum(r["mixed"] for r in group),
                            gain=mean(r["gain"] for r in group), value=mean(r["value"] for r in group),
                            screening=mean(r["screening"] for r in group)))
    write_csv(output / "feedback-mix.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
