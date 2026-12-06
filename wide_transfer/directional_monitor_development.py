"""Compare change alarms driven by continuation error, novelty, and return."""

import argparse
from bisect import bisect_right, insort
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, PlanningModel, Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.transport_panel import TransportEpisodes
from wide_transfer.typed_panel import FAMILIES as TYPED_FAMILIES, Pendulum
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("taxi", "pendulum")
ARMS = ("return", "novelty", "absolute_error", "value_shortfall", "value_or_return")
DRAWS = range(886000, 886016)
CALIBRATION = 32
ALARM_LEVEL = 0.05


class PendulumEpisodes(EnvelopeEpisodes):
    def __init__(self, regime, switch, seed):
        spec = TYPED_FAMILIES["pendulum"]
        self.task = Pendulum(Random(seed), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features,
                                           self.task.extremes, fixed_retreat=spec.baseline,
                                           early_exit_floor=1.0, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None


def environment(family, regime, switch, seed):
    return TransportEpisodes("taxi", regime, switch, seed) if family == "taxi" else PendulumEpisodes(regime, switch, seed)


class SequentialRanks:
    def __init__(self, seed, calibration):
        self.rng = Random(seed)
        self.sorted = sorted((value, self.rng.random()) for value in calibration)
        self.looks, self.active = 0, 0.0

    def observe(self, value):
        entry = value, self.rng.random()
        higher = len(self.sorted) - bisect_right(self.sorted, entry)
        insort(self.sorted, entry)
        upper_tail = (higher + self.rng.random()) / len(self.sorted)
        self.looks += 1
        weight = 1 / (self.looks * (self.looks + 1))
        self.active = (self.active + weight) / (2 * sqrt(max(1e-12, upper_tail)))
        return self.active + 1 / (self.looks + 1)


class DirectionalScores:
    def __init__(self, model, policy):
        self.model = model
        self.value = [np.zeros(len(model.contexts))]
        self.forecast = [None]
        for remaining in range(1, model.interface.horizon + 1):
            q = model.values(self.value[-1], unknown=model.ref)
            choices = [model.action_index[policy.action(policy.representation.start(context[0]), remaining)]
                       for context in model.contexts]
            self.value.append(q[np.arange(len(choices)), choices])
            self.forecast.append(q)

    def score(self, trial):
        model, observation = self.model, trial.observation
        distances, losses, novel = [], [], []
        for remaining, action, result in trial.trace:
            current, following = model.indices.get((observation,)), model.indices.get((result.observation,))
            observation = result.observation
            if action == model.interface.fallback:
                continue
            index = model.action_index[action]
            unseen = current is None or model.counts[current, index] < 3
            novel.append(float(unseen))
            if unseen:
                continue
            forecast = self.forecast[remaining][current, index]
            realized = result.reward
            if not result.done:
                realized += self.value[remaining - 1][following] if following is not None else model.ref
            error = forecast - min(realized, 1.0)
            distances.append(abs(error))
            losses.append(max(0.0, error) * max(0.0, forecast - model.ref))
        return (1 - trial.returned, mean(novel) if novel else 0.0,
                max(distances, default=0.0), max(losses, default=0.0))


def sample(world, policy):
    return episode(world, world.spent + world.interface.horizon + 1, policy)


def challenge(family, regime, seed, switch, policy, scores, calibration):
    world = environment(family, regime, switch, f"release:{seed}")
    watches = [SequentialRanks(f"rank:{seed}", column) for column in zip(*calibration, strict=True)]
    first, after = [None] * len(ARMS), []
    try:
        while world.spent + world.interface.horizon + 1 <= switch + 2048:
            trial = sample(world, policy)
            if trial.start >= switch:
                after.append(trial.returned)
            evidence = [watch.observe(value) for watch, value in zip(watches, scores.score(trial), strict=True)]
            for i, wealth in enumerate(evidence):
                if first[i] is None and wealth >= 1 / ALARM_LEVEL:
                    first[i] = world.spent
            if first[-1] is None and max(evidence[0], evidence[3]) >= 2 / ALARM_LEVEL:
                first[-1] = world.spent
    finally:
        world.close()
    return first, mean(after) if after else world.interface.fixed_retreat


def case(family, draw):
    seed = f"directional-monitor:{family}:{draw}"
    switch = Random(seed).randint(512, 1023)
    world = environment(family, "stationary", 0, f"fit:{seed}")
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        bank = {name: DeadlineController(Controller(policy.representation, policy.fallback, policy.table))
                if isinstance(policy, Controller) else DeadlineController(policy)
                for name, policy in fit.bank().items() if name in ("compact", "partial_pool", "feedback")}
        chosen, _ = select(world, bank, world.spent + BUDGET.screen)
        policy = bank[chosen]
        scores = DirectionalScores(PlanningModel(fit.state.models[0], fit.state), policy)
    finally:
        world.close()
    audit = environment(family, "stationary", 0, f"audit:{seed}")
    try:
        approved = normalized_audit(audit, policy, reference, 4096, 1, 0.0)["bound"] > 0
    finally:
        audit.close()
    if approved:
        world = environment(family, "stationary", 0, f"calibration:{seed}")
        try:
            calibration = [scores.score(sample(world, policy)) for _ in range(CALIBRATION)]
        finally:
            world.close()
    for regime in REGIMES:
        alarms, value = challenge(family, regime, seed, switch, policy, scores, calibration) if approved else (
            [None] * len(ARMS), baseline)
        for arm, alarm in zip(ARMS, alarms, strict=True):
            delay = alarm - switch if alarm is not None else None
            yield dict(family=family, regime=regime, draw=draw, arm=arm, approved=approved, value=value,
                       before=delay is not None and delay <= 0, early=delay is not None and 0 < delay <= 1024,
                       alarm=alarm is not None, delay=delay)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if row["arm"] == arm and row["regime"] == regime]
            summary.append(dict(family=family, regime=regime, arm=arm, draws=len(group), value=mean(r["value"] for r in group),
                                **{field: sum(row[field] for row in group) for field in ("approved", "alarm", "before", "early")}))
    write_csv(output / "directional-monitor.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
