"""Search protected feedback controllers using observed actions and episode outcomes."""

import argparse
from dataclasses import dataclass
from itertools import product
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
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.stabilizable_feedback_development import REGIMES, WORLDS
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("ordinary", "direct_return", "return_and_survival")
DRAWS = range(1057900, 1057908)
SHARDS = 4
SMOKE = 1057960
INITIAL = 2048
ROUNDS = 16
POPULATION = 6
RESETS_PER_POLICY = 2
ELITES = 2
MAX_STATE_DIRECTIONS = 8
MAX_COMMAND_DIRECTIONS = 3


@dataclass(frozen=True)
class Geometry:
    actions: np.ndarray
    commands: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    basis: np.ndarray
    agreement: float

    def features(self, observation):
        vector = np.clip((observation.public - self.center) / self.scale, -4, 4)
        return np.r_[1., vector @ self.basis]


def measure(world, fit, actions, seed):
    rng = Random(f"protected-effect-query:{seed}")
    interface = world.interface
    groups = [[], []]
    for index in range(ROUNDS):
        ordered = list(actions)
        rng.shuffle(ordered)
        for command in ordered:
            pulse = ContextPulse((command,), interface.horizon, interface.fallback)
            trace = episode(world, BUDGET.fit, pulse)
            learn_trial(fit, trace, interface.fallback)
            before, (_, _, outcome) = trace.observation, trace.trace[0]
            if isinstance(before, PublicVector) and isinstance(outcome.observation, PublicVector):
                groups[index % 2].append((before.public, command, outcome.observation.public))
    if not all(groups):
        return None
    states = np.asarray([row[0] for group in groups for row in group])
    if not np.isfinite(states).all() or states.shape[1] > 128:
        return None
    width = states.shape[1] // 2
    scales = np.maximum(np.quantile(states[:, :width], .9, axis=0) - np.quantile(states[:, :width], .1, axis=0), .025)
    center = np.median(states[:, :width], axis=0)
    effects = []
    for group in groups:
        before, command, after = (np.asarray(column) for column in zip(*group, strict=True))
        labels = command[:, None] == actions
        if (labels.sum(axis=0) < 3).any() or not np.isfinite(after).all():
            return None
        features = np.column_stack(((before[:, :width] - center) / scales, labels))
        effect = ridge(features, (after[:, :width] - before[:, :width]) / scales, .10)[-len(actions):]
        effects.append(effect - effect.mean(axis=0))
    norms = [float(np.linalg.norm(effect)) for effect in effects]
    if min(norms) < 1e-6:
        return None
    agreement = float(np.sum(effects[0] * effects[1]) / np.prod(norms))
    if agreement < .85:
        return None
    pooled = (effects[0] + effects[1]) / 2
    _, singular, directions = np.linalg.svd(pooled, full_matrices=False)
    explained = np.cumsum(singular ** 2) / np.sum(singular ** 2)
    dimension = min(MAX_COMMAND_DIRECTIONS, int(np.searchsorted(explained, .85)) + 1)
    if explained[dimension - 1] < .70:
        return None
    commands = pooled @ directions[:dimension].T
    commands /= np.maximum(np.max(np.abs(commands), axis=0), 1e-8)

    observed = np.asarray([result.observation.public for trial in fit.trials for _, action, result in trial.trace
                           if action != interface.fallback and isinstance(result.observation, PublicVector)])
    if len(observed) < 32 or not np.isfinite(observed).all():
        return None
    low, middle, high = np.quantile(observed, (.10, .50, .90), axis=0)
    scale = np.maximum(high - low, .025)
    middle[:width] = center
    middle[width:] = 0
    encoded = np.clip((observed - middle) / scale, -4, 4)
    _, variation, vectors = np.linalg.svd(encoded, full_matrices=False)
    keep = min(MAX_STATE_DIRECTIONS, int((variation > .025 * variation[0]).sum()))
    if keep == 0:
        return None
    return Geometry(np.asarray(actions), commands, middle, scale, vectors[:keep].T, agreement)


class DirectFeedback:
    representation = Representation()

    def __init__(self, geometry, weights, fallback):
        self.geometry, self.weights, self.fallback = geometry, weights, fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        desired = np.clip(self.geometry.features(context[0]) @ self.weights, -1, 1)
        return int(self.geometry.actions[np.square(self.geometry.commands - desired).sum(axis=1).argmin()])


def optimize(world, fit, geometry, survival, seed):
    interface = world.interface
    floor, fallback = interface.fixed_retreat, interface.fallback
    width, dimension = geometry.basis.shape[1] + 1, geometry.commands.shape[1]
    rng = np.random.default_rng(Random(f"direct-feedback-populations:{seed}").getrandbits(64))
    center = np.zeros((width, dimension))
    scale = .7
    proposals = []
    all_tasks, positive, longest = 0, 0, 0
    started = world.spent
    while world.spent + POPULATION * RESETS_PER_POLICY * (interface.horizon + 1) <= BUDGET.fit:
        directions = rng.normal(size=(POPULATION // 2, width, dimension))
        batch = np.concatenate((center + scale * directions, center - scale * directions))
        batch[0] = center
        scores = []
        for weights in batch:
            policy = DeadlineController(DirectFeedback(geometry, weights, fallback))
            trials = [episode(world, BUDGET.fit, policy) for _ in range(RESETS_PER_POLICY)]
            lengths = [sum(command != fallback for _, command, _ in trial.trace) for trial in trials]
            rewards = [trial.returned for trial in trials]
            for trial in trials:
                learn_trial(fit, trial, fallback)
            all_tasks += len(trials)
            positive += sum(reward > floor for reward in rewards)
            longest = max(longest, *lengths)
            score = (mean(rewards), min(lengths) if survival else 0, mean(lengths) if survival else 0)
            scores.append((score, weights, policy))
        scores.sort(key=lambda value: value[0], reverse=True)
        center = np.mean([weights for _, weights, _ in scores[:ELITES]], axis=0)
        scale = max(.20, .94 * scale)
        proposals.extend(scores[:ELITES])
    proposals.sort(key=lambda value: value[0], reverse=True)
    finalists = []
    signatures = set()
    for _, weight, policy in proposals:
        signature = weight.tobytes()
        if signature not in signatures:
            finalists.append(policy)
            signatures.add(signature)
            if len(finalists) == ELITES:
                break
    interactions = world.spent - started
    return finalists, dict(search_episodes=all_tasks, search_interactions=interactions, search_rewards=positive, longest=longest)


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"direct-feedback:{family}:{draw}"
    common = None
    for arm in ARMS:
        environment = expose_public(make(family, mode, 0, f"training:{seed}"))
        try:
            world = CheckedTrials(environment)
            interface = world.interface
            floor, fallback = interface.fixed_retreat, interface.fallback
            actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
            fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
            fit.advance(world, INITIAL, INITIAL)
            geometry = measure(world, fit, actions, seed)
            digest = probe_digest(fit.trials)
            if common is not None and common != digest:
                raise ValueError("the proposal arms changed the initial intervention evidence")
            common = digest
            finalists, explored = [], dict(search_episodes=0, search_interactions=0, search_rewards=0, longest=0)
            if geometry is not None and arm != "ordinary":
                finalists, explored = optimize(world, fit, geometry, arm == "return_and_survival", seed)
            fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
            if environment.blocked or world.spent != BUDGET.fit:
                raise ValueError("direct feedback exploration left the protected fit budget")
            bank = build_bank(fit)
        finally:
            environment.close()

        offered = {}
        for index in range(ELITES):
            name = f"direct_feedback_{index}"
            bank[name] = finalists[index] if index < len(finalists) else bank["compact"]
            if index < len(finalists):
                offered[name] = bank[name]
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            if screening.blocked:
                raise ValueError("the direct feedback bank exceeded the protected command interface")
        finally:
            screening.close()
        value, _, approved, scored = assess(make, family, mode, seed, bank[selected])
        yield dict(family=family, regime=mode, draw=draw, arm=arm, common_hash=common, geometry=geometry is not None,
                   geometry_agreement=geometry.agreement if geometry is not None else None, offered=bool(offered),
                   selected=selected in offered, approved=approved, paid_loss=any(t.returned < floor for t in scored),
                   value=value, released=value if approved else floor, **explored)


def study(family, shard, output, smoke):
    modes = ("stationary",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        paired = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        flags = ("geometry", "offered", "selected", "approved", "paid_loss")
        values = ("search_episodes", "search_interactions", "search_rewards", "longest", "value", "released")
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(paired),
                          **{key: sum(r[key] for r in paired) for key in flags},
                          **{key: mean(r[key] for r in paired) for key in values}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "direct-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
