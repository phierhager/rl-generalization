"""Test control objectives inferred from the ends of protected episodes."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.action_geometry_development import ridge
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_development import WORLDS as CONTINUOUS
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import PublicVector, assess, collect, expose_public
from wide_transfer.structured_decisions import build_bank
from wide_transfer.temporal_portfolio_panel import NativeEpisodes
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {"quadruple_tank": NativeEpisodes, **CONTINUOUS}
REGIMES = ("stationary", "dynamics", "objective", "observation", "actions")
ARMS = ("ordinary", "reset_center", "inferred_goal", "checked_goal")
DRAWS = range(1062800, 1062808)
ENGINEERING = 1062860
SHARDS = 4
WINDOW = 5


def episodes(trials, actions):
    transitions, terminals, resets = [], [], []
    for index, trial in enumerate(trials):
        before = trial.observation
        if not isinstance(before, PublicVector):
            continue
        resets.append(before.public)
        seen = []
        for _, action, outcome in trial.trace:
            after = outcome.observation
            if action in actions and isinstance(before, PublicVector) and isinstance(after, PublicVector):
                transitions.append((index, before.public, actions[action], after.public))
                seen.append(after.public)
            before = after
        if seen and trial.trace[-1][2].done:
            remaining, command, _ = trial.trace[-1]
            if command in actions or remaining == 1:
                suffix = np.asarray(seen[-WINDOW:])
                window = np.pad(suffix, ((WINDOW - len(suffix), 0), (0, 0)), mode="edge")
                terminals.append((index, window, trial.returned))
    return transitions, terminals, np.asarray(resets)


def area(costs, positive):
    count = int(positive.sum())
    if min(count, len(positive) - count) < 2:
        return np.zeros(costs.shape[1])
    ranks = rankdata(-costs, axis=0)
    return (ranks[positive].sum(axis=0) - count * (count + 1) / 2) / (count * (len(positive) - count))


def goal_distance(windows, center, radius):
    return np.max(np.abs((windows - center) / radius), axis=1)


@dataclass(frozen=True)
class Goal:
    fields: np.ndarray
    center: np.ndarray
    radius: np.ndarray
    validation: float


def fit_goal(terminals, center, scale, reference):
    if len(terminals) < 12:
        return None
    trial, windows, returns = (np.asarray(part) for part in zip(*terminals, strict=True))
    windows = (windows - center) / scale
    winning = returns > reference
    if winning.sum() < 6:
        return None
    positive = winning & (returns >= np.median(returns[winning]))
    fold = trial % 3
    centers, radii, marginal = [], [], []
    for index in (0, 1):
        examples = windows[positive & (fold == index)].reshape(-1, windows.shape[-1])
        if positive[fold == index].sum() < 2:
            return None
        location = np.median(examples, axis=0)
        radius = np.maximum(np.quantile(np.abs(examples - location), .90, axis=0), .05)
        held = fold == 1 - index
        marginal.append(area(goal_distance(windows[held], location, radius), positive[held]))
        centers.append(location)
        radii.append(radius)
    strength = np.minimum(*marginal)
    fields = np.argsort(-strength, kind="stable")[:4]
    fields = fields[strength[fields] >= .65]
    if len(fields) == 0:
        return None
    location = np.mean(centers, axis=0)[fields]
    radius = np.mean(radii, axis=0)[fields]
    held = fold == 2
    joint = goal_distance(windows[held][..., fields], location, radius).max(axis=1, keepdims=True)
    score = float(area(joint, positive[held])[0])
    return Goal(fields, location, radius, score) if score >= .65 else None


@dataclass(frozen=True)
class Dynamics:
    coefficients: np.ndarray
    actions: tuple[int, ...]
    ratio: float


def fit_dynamics(transitions, actions, center, scale, goal):
    trial, current, command, following = (np.asarray(part) for part in zip(*transitions, strict=True))
    current, following = (current - center) / scale, (following - center) / scale
    delta = (following - current)[:, goal.fields]
    fold = trial % 3
    counts = np.asarray([[len(np.unique(trial[(fold == group) & (command == index)]))
                          for index in range(len(actions))] for group in (0, 1)])
    supported = np.flatnonzero(counts.min(axis=0) >= 2)
    if len(supported) < 2:
        return None
    one_hot = command[:, None] == supported
    keep = one_hot.any(axis=1)
    design = np.column_stack((current, one_hot))
    coefficients = np.asarray([ridge(design[keep & (fold == group)], delta[keep & (fold == group)], .1)
                               for group in (0, 1)])
    held = keep & (fold == 2)
    reference = np.mean(np.square(delta[held] / goal.radius)) if held.any() else 0.
    if reference <= 1e-12:
        return None
    residuals = (design[held] @ coefficients - delta[held]) / goal.radius
    ratio = float(np.square(residuals).mean(axis=(1, 2)).max() / reference)
    if not np.isfinite(ratio) or ratio > .90:
        return None
    return Dynamics(coefficients, tuple(actions[index] for index in supported), ratio)


class TerminalFeedback(Controller):
    def __init__(self, interface, model, goal, center, scale, target, robust):
        super().__init__(Representation(), interface.fallback)
        self.model, self.goal, self.center, self.scale, self.target = model, goal, center, scale, target
        self.matrices = model.coefficients if robust else model.coefficients.mean(axis=0, keepdims=True)

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        state = (context[0].public - self.center) / self.scale
        width = len(state)
        drift = state @ self.matrices[:, :width] + state[self.goal.fields]
        following = drift[:, None, :] + self.matrices[:, width:]
        cost = np.square((following - self.target) / self.goal.radius).mean(axis=2).max(axis=0)
        return self.model.actions[int(cost.argmin())]


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"terminal-feedback:{family}:{draw}"
    fit, interface, spent = collect(make, family, regime, seed)
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    transitions, terminals, resets = episodes(fit.trials, {action: index for index, action in enumerate(actions)})
    snapshot = np.asarray([before for _, before, _, _ in transitions])
    goal = model = None
    if snapshot.ndim == 2 and 0 < snapshot.shape[1] <= 64:
        low, center, high = np.quantile(snapshot, (.10, .50, .90), axis=0)
        scale = np.maximum(high - low, .01)
        goal = fit_goal(terminals, center, scale, interface.fixed_retreat)
        if goal is not None:
            model = fit_dynamics(transitions, actions, center, scale, goal)

    ranking = expose_public(make(family, regime, 0, f"screening:{seed}"))
    try:
        bank = build_bank(fit)
        selected, _ = select(CheckedTrials(ranking), bank, BUDGET.screen)
        if ranking.blocked:
            raise ValueError("the candidate screen exceeded its protected catalogue")
    finally:
        ranking.close()

    alternatives = [bank[selected]] * 3
    if model is not None:
        reset = ((np.median(resets, axis=0) - center) / scale)[goal.fields]
        alternatives = [DeadlineController(TerminalFeedback(interface, model, goal, center, scale, target, robust))
                        for target, robust in ((reset, False), (goal.center, False), (goal.center, True))]
    digest = probe_digest(fit.trials)
    for arm, policy in zip(ARMS, (bank[selected], *alternatives), strict=True):
        value, _, certified, trials = assess(make, family, regime, seed, policy)
        floor = interface.fixed_retreat
        yield dict(family=family, regime=regime, draw=draw, arm=arm, fit_hash=digest, spent=spent,
                   fields=" ".join(str(i) for i in goal.fields) if goal else "",
                   terminal_count=len(terminals), positive=sum(row[2] > floor for row in terminals),
                   goal_auc=goal.validation if goal else None, forecast_ratio=model.ratio if model else None,
                   offered=model is not None and arm != "ordinary", certified=certified, value=value,
                   released=value if certified else floor, harm=any(trial.returned < floor for trial in trials))


def study(family, shard, output, smoke):
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    regimes = ("stationary", "objective") if smoke else REGIMES
    rows = [row for draw, regime in product(draws, regimes) for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
