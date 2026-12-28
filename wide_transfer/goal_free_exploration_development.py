"""Test whether controlling an observed feature can help find reward before its goal is known."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.action_geometry_development import ridge
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.termination_proxy_development import REGIMES, WORLDS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("ordinary", "physical_feedback", "shuffled_feedback")
DRAWS = range(900640, 900646)
SHARDS = 3
INITIAL = 2048
COMMON = 4096
DWELL = 4
SEQUENCE = 24
WIDTH = 4


def protected_prefix(world, model, seed):
    model.advance(world, INITIAL, INITIAL)
    horizon, fallback = world.interface.horizon, world.interface.fallback
    allowed = tuple(sorted((set(world.interface.deployment) & set(world.interface.protected)) - {fallback}))
    steps = min(horizon - 1, SEQUENCE)
    rng = Random(f"protected-pulses:{seed}")
    evidence = []
    for _ in range((COMMON - world.spent) // (steps + 2)):
        commands = tuple(action for choice in rng.choices(allowed, k=(steps + DWELL - 1) // DWELL)
                         for action in (choice,) * DWELL)[:steps]
        trial = episode(world, COMMON, ContextPulse(commands, horizon, fallback))
        learn_trial(model, trial, fallback)
        evidence.append(trial)
    model.advance(world, COMMON, COMMON - world.spent)
    return allowed, evidence


class PulseEffects:
    def __init__(self, actions, trials):
        pool, endpoints = [[], [], []], []
        for index, trial in enumerate(trials):
            physical = [(a, result.observation) for _, a, result in trial.trace if a in actions]
            if not physical:
                continue
            states = [trial.observation, *(token for _, token in physical)]
            endpoints.append(states[-1].public)
            for step in range(0, len(physical) - DWELL + 1, DWELL):
                action = physical[step][0]
                pool[index % 3].append((states[step].public, action, states[step + DWELL].public))
        self.actions = np.asarray(actions)
        self.dimensions, self.validation_error = 0, None
        if min(map(len, pool)) < 2 * len(actions):
            return
        observed = np.asarray([first for rows in pool[:2] for first, _, _ in rows])
        low, self.center, high = np.quantile(observed, (.10, .50, .90), axis=0)
        self.scale = np.maximum(high - low, .025)
        observed = self.encode(observed)
        self.minimum, self.maximum = observed.min(axis=0) - .50, observed.max(axis=0) + .50
        estimates = []
        for rows in pool:
            start, command, end = (np.asarray(column) for column in zip(*rows, strict=True))
            before, after = self.encode(start), self.encode(end)
            design = np.column_stack((np.ones(len(rows)), before, command[:, None] == self.actions))
            estimates.append(ridge(design, after - before, 2.0))
        nominal, alternate, check = estimates
        offset = (nominal[-len(actions):] + alternate[-len(actions):]) / 2
        offset -= offset.mean(axis=0)
        verified = check[-len(actions):] - check[-len(actions):].mean(axis=0)
        alignment = np.sum(offset * verified, axis=0)
        energy = np.sum(offset ** 2, axis=0)
        norm = np.sqrt(energy * np.sum(verified ** 2, axis=0))
        consistent = (alignment >= .75 * norm) & (energy >= .01) & (norm > 1e-8)
        if not consistent.any():
            return
        self.weights = np.where(consistent, energy / np.maximum(energy.max(), 1e-8), 0)
        self.dimensions = int(consistent.sum())
        self.change = (nominal + alternate) / 2
        start, command, end = (np.asarray(column) for column in zip(*pool[2], strict=True))
        before, after = self.encode(start), self.encode(end)
        prediction = before + np.column_stack((np.ones(len(start)), before, command[:, None] == self.actions)) @ self.change
        self.validation_error = float(np.sqrt(np.mean(self.distance(prediction, after))))
        self.targets = self.encode(np.asarray(endpoints))

    def encode(self, vector):
        return (vector - self.center) / self.scale

    def distance(self, states, target):
        return ((states - target) ** 2) @ self.weights

    def choose(self, state, target, order, depth):
        states, starts = state[None], np.zeros(1, dtype=int)
        offsets = self.change[-len(self.actions):][order]
        controlled = self.change[1:-len(self.actions)]
        for step in range(depth):
            predicted = np.repeat(states + states @ controlled + self.change[0], len(self.actions), axis=0)
            predicted = np.clip(predicted + np.tile(offsets, (len(states), 1)), self.minimum, self.maximum)
            starts = np.arange(len(self.actions)) if step == 0 else np.repeat(starts, len(self.actions))
            ranks = self.distance(predicted, target)
            keep = np.argsort(ranks, kind="stable")[:WIDTH]
            states, starts = predicted[keep], starts[keep]
        return int(self.actions[starts[0]])


class TargetFeedback:
    representation = Representation()

    def __init__(self, dynamics, target, order, horizon, fallback):
        self.dynamics, self.target, self.order, self.fallback = dynamics, target, order, fallback
        self.horizon = horizon
        self.table, self.guards = {}, {}
        self.left = 0

    def action(self, context, remaining, abort=False):
        if remaining == self.horizon:
            self.left = 0
        if remaining <= 1 or abort:
            return self.fallback
        if not self.left:
            state = self.dynamics.encode(context[0].public)
            depth = min(3, (remaining - 2) // DWELL + 1)
            self.current = self.dynamics.choose(state, self.target, self.order, depth)
            self.left = DWELL
        self.left -= 1
        return self.current


def probe_targets(world, fit, dynamics, targets, shuffled_feedback, seed):
    horizon, floor, fallback = world.interface.horizon, world.interface.fixed_retreat, world.interface.fallback
    rng = Random(f"targets:{seed}")
    shuffler = Random(f"action-permutations:{seed}")
    opportunities = (BUDGET.fit - world.spent) // (horizon + 1)
    positives, progress = [], []
    for _ in range(opportunities):
        target = targets[rng.randrange(len(targets))]
        order = list(range(len(dynamics.actions)))
        if shuffled_feedback:
            original = order.copy()
            shuffler.shuffle(order)
            if original == order:
                order = [*order[1:], order[0]]
        policy = DeadlineController(TargetFeedback(dynamics, target, order, horizon, fallback))
        trial = episode(world, BUDGET.fit, policy)
        learn_trial(fit, trial, fallback)
        initial = dynamics.encode(trial.observation.public)
        visits = [dynamics.encode(result.observation.public) for _, a, result in trial.trace if a != fallback]
        progress.append(float(dynamics.distance(initial, target) - min(dynamics.distance(visits, target))))
        if trial.returned > floor:
            positives.append((trial.returned, target, order))
    return positives, progress


def compare(family, mode, draw, arms, namespace, target_source):
    make = WORLDS[family]
    seed = f"{namespace}:{family}:{draw}"
    shared, dynamics = None, None
    for arm in arms:
        environment = expose_public(make(family, mode, 0, f"training:{seed}"))
        try:
            world = CheckedTrials(environment)
            horizon, floor, fallback = world.interface.horizon, world.interface.fixed_retreat, world.interface.fallback
            fit = ReplanningFit(world.interface, f"learner:{seed}", floor, previous={}, archives={})
            actions, probes = protected_prefix(world, fit, seed)
            evidence = probe_digest(fit.trials)
            if shared is None:
                shared, dynamics = evidence, PulseEffects(actions, probes)
            elif evidence != shared:
                raise ValueError("the protected calibration histories did not match")

            first = len(fit.trials)
            positives, progress = [], []
            targets, shuffled, diagnostic = target_source(arm, dynamics, fit.trials, actions)
            if targets is not None:
                positives, progress = probe_targets(world, fit, dynamics, targets, shuffled, seed)
            fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
            bank = build_bank(fit)
            if world.spent != BUDGET.fit or environment.blocked:
                raise ValueError("target probes exceeded their protected allocation")
            if positives:
                _, target, order = max(positives, key=lambda value: value[0])
                bank["goal_probe"] = DeadlineController(TargetFeedback(dynamics, target, order, horizon, fallback))
            else:
                bank["goal_probe"] = bank["compact"]
        finally:
            environment.close()

        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        finally:
            screening.close()
        value, _, approved, _ = assess(make, family, mode, seed, bank[selected])
        yield dict(family=family, regime=mode, draw=draw, arm=arm, checked_directions=dynamics.dimensions,
                   forecast_error=dynamics.validation_error, common_hash=shared, goal_trials=len(progress),
                   goal_rewards=len(positives), progress=mean(progress) if progress else None,
                   initial_rewards=sum(row.returned > floor for row in fit.trials[:first]),
                   later_rewards=sum(row.returned > floor for row in fit.trials[first:]),
                   selected=selected, approved=approved, value=value, released=value if approved else floor, **diagnostic)


def original_targets(arm, dynamics, _trials, _actions):
    targets = dynamics.targets if arm != "ordinary" and dynamics.dimensions else None
    return targets, arm == "shuffled_feedback", {}


def case(family, mode, draw):
    return compare(family, mode, draw, ARMS, "public-target-exploration", original_targets)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              approved=sum(row["approved"] for row in group),
                              **{field: mean(row[field] for row in group) for field in
                                 ("checked_directions", "goal_trials", "goal_rewards", "initial_rewards", "later_rewards", "value", "released")},
                              **{field: mean(values) if (values := [row[field] for row in group if row[field] is not None]) else None
                                 for field in ("forecast_error", "progress")}))
    write_csv(output / "goal-free-exploration.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
