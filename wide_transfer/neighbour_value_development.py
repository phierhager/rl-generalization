"""Compare direct returns and composed values on the same protected transitions."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial import cKDTree

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.conjunctive_exploration_development import REGIMES, SHARED, Routed, learn_rules
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.incomplete_action_planning_development import PlanningReadout
from wide_transfer.learned_readout_memory_development import DESIGNS, native, raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import PublicVector, assess
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import PortfolioFit


ARMS = ("ordinary_bank", "observed_return", "composed", "checked_composed")
DRAWS = range(1061900, 1061908)
SHARDS = 4
ENGINEERING = 1061960
NEIGHBOURS, RADIUS, MAX_DEPTH = 12, .40, 32


@dataclass(frozen=True)
class Archive:
    before: np.ndarray
    after: np.ndarray
    commands: np.ndarray
    trials: np.ndarray
    gain: np.ndarray
    terminal: np.ndarray
    observed: np.ndarray


def observations(trials, actions, floor):
    rows = []
    for number, trial in enumerate(trials):
        before = trial.observation
        for _, action, result in trial.trace:
            after = result.observation
            if action in actions and isinstance(before, PublicVector) and isinstance(after, PublicVector):
                gain = (result.reward - floor) / (1 - floor) if result.done else 0.
                rows.append((raw(before), raw(after), action, number, gain, result.done,
                             max(0., (trial.returned - floor) / (1 - floor))))
            before = after
    return Archive(*(np.asarray(part) for part in zip(*rows, strict=True))) if rows else None


class Readout:
    def __init__(self, first):
        self.keep = np.ptp(first, axis=0) > 1e-9
        values = first[:, self.keep]
        self.center = np.median(values, axis=0)
        low, high = np.quantile(values, (.05, .95), axis=0)
        self.scale = np.maximum(high - low, .20 * np.ptp(values, axis=0)) * np.sqrt(values.shape[1])

    def encode(self, values):
        return (values[..., self.keep] - self.center) / self.scale


class Neighbourhood:
    def __init__(self, geometry, commands, episodes, allowed, actions, minimum):
        self.episodes = episodes
        self.minimum = minimum
        self.by_action = []
        for action in actions:
            eligible = np.flatnonzero(allowed & (commands == action))
            tree = cKDTree(geometry[eligible]) if len(eligible) else None
            self.by_action.append((tree, eligible))

    def queries(self, geometry):
        shape = (len(self.by_action), len(geometry), NEIGHBOURS)
        indices = np.zeros(shape, dtype=np.int32)
        weights = np.zeros(shape, dtype=float)
        for command, (tree, eligible) in enumerate(self.by_action):
            if tree is None:
                continue
            count = min(NEIGHBOURS, len(eligible))
            distance, index = tree.query(geometry, k=tuple(range(1, count + 1)), distance_upper_bound=RADIUS)
            rows = eligible[np.minimum(index, len(eligible) - 1)]
            labels = self.episodes[rows]
            unique = np.isfinite(distance)
            for rank in range(1, count):
                used = (labels[:, rank, None] == labels[:, :rank]) & unique[:, :rank]
                unique[:, rank] &= ~used.any(axis=1)
            local = np.exp(-np.square(distance / RADIUS)) * unique
            total = local.sum(axis=1)
            make_prediction = unique.sum(axis=1) >= self.minimum
            local = np.divide(local, total[:, None], out=np.zeros_like(local), where=make_prediction[:, None])
            indices[command, :, :count] = rows
            weights[command, :, :count] = local
        return indices, weights


def predict(queries, targets):
    return np.minimum.reduce([(weights * targets[indices]).sum(axis=-1) for indices, weights in queries])


def backups(archive, neighbourhoods, readout, depth):
    queries = [model.queries(readout.encode(archive.after)) for model in neighbourhoods]
    gain = archive.gain
    continuation = ~archive.terminal
    values = [np.zeros_like(gain), gain]
    for _ in range(1, depth):
        future = predict(queries, values[-1]).max(axis=0)
        values.append(gain + continuation * future)
    return values


class SupportedValue(Controller):
    def __init__(self, model, readout, actions, fallback, targets, direct):
        super().__init__(Representation(), fallback)
        self.model, self.readout, self.actions = model, readout, actions
        self.targets, self.direct = targets, direct

    def choose(self, observation, remaining):
        if not isinstance(observation, PublicVector) or remaining <= 1:
            return self.fallback, 0.
        geometry = self.readout.encode(raw(observation)[None, :])
        queries = [neighbours.queries(geometry) for neighbours in self.model]
        targets = self.targets[-1 if self.direct else min(remaining - 1, len(self.targets) - 1)]
        values = predict(queries, targets).ravel()
        selected = int(values.argmax())
        return (self.actions[selected], float(values[selected])) if values[selected] > 0 else (self.fallback, 0.)

    def action(self, context, remaining, abort=False):
        return self.fallback if abort else self.choose(context[0], remaining)[0]


def candidates(interface, trials, actions):
    fallback = DeadlineController(Controller(Representation(), interface.fallback))
    archive = observations(trials, actions, interface.fixed_retreat)
    if archive is None or not np.any(archive.gain > 0) or not np.any(np.ptp(archive.before, axis=0) > 1e-9):
        return {arm: fallback for arm in ARMS[1:]}
    readout = Readout(archive.before)
    geometry = readout.encode(archive.before)
    group = archive.trials % 2
    pools = [Neighbourhood(geometry, archive.commands, archive.trials, group >= 0, actions, 1)]
    halves = [Neighbourhood(geometry, archive.commands, archive.trials, group == split, actions, 2) for split in (0, 1)]
    depth = min(MAX_DEPTH, interface.horizon - 1)
    targets = ([archive.observed], backups(archive, pools, readout, depth), backups(archive, halves, readout, depth))
    options = {}
    for arm, model, values in zip(ARMS[1:], (pools, pools, halves), targets, strict=True):
        base = SupportedValue(model, readout, actions, interface.fallback, values, arm == "observed_return")
        options[arm] = DeadlineController(base)
    return options


def training(family, regime, seed):
    source = native(family, regime, f"fitting:{seed}")
    ledger = PayoffObserver(source)
    try:
        world = CheckedTrials(source)
        actions = tuple(action for action in world.interface.protected if action != world.interface.fallback)
        fit = PortfolioFit(world.interface, f"fit:{seed}", ledger.floor)
        fit.advance(world, SHARED, SHARED)
        rules = learn_rules(fit.trials, actions, ledger.floor)
        readout = PlanningReadout(actions, f"continuation:{seed}", ledger.floor, "current_frame", ())
        for trial in fit.trials:
            readout.replay(trial)
        fit.explore = readout
        fit.advance(Routed(world, rules, actions, "conjunctions", seed), BUDGET.fit, BUDGET.fit - SHARED)
        if source.blocked or world.spent != BUDGET.fit:
            raise ValueError("the shared exploration exceeded its protected catalogue or budget")
        return fit, actions, any(outcome.reward < ledger.floor for outcome in ledger.paid)
    finally:
        source.close()


def make(family, mode, _switch, seed):
    return native(family, mode, seed)


def case(family, regime, draw):
    seed = f"neighbour-value:{family}:{draw}"
    fit, actions, paid_loss = training(family, regime, seed)
    floor, horizon = fit.state.interface.fixed_retreat, fit.state.interface.horizon
    captured = probe_digest(fit.trials)
    bank = build_bank(fit)
    environment = native(family, regime, f"screen:{seed}")
    try:
        selected, _ = screen(CheckedTrials(environment), bank, BUDGET.screen, BUDGET)
        if environment.blocked:
            raise ValueError("the comparison screen left the protected catalogue")
    finally:
        environment.close()
    controllers = dict(ordinary_bank=bank[selected], **candidates(fit.state.interface, fit.trials, actions))
    for arm, policy in controllers.items():
        value, actions_used, approved, replays = assess(make, family, regime, seed, policy)
        if any(trial.returned < floor for trial in replays):
            raise ValueError("the independent comparison observed an invalid protected payout")
        predictions = [policy.base.choose(trial.observation, horizon)[1] for trial in replays] if isinstance(
            policy.base, SupportedValue) else []
        yield dict(family=family, regime=regime, draw=draw, arm=arm, source=captured, fit_interactions=BUDGET.fit,
                   rewarding_trials=sum(trial.returned > floor for trial in fit.trials),
                   offered=arm == "ordinary_bank" or bool(predictions), positive_starts=sum(value > 0 for value in predictions),
                   approved=approved, exploration_paid_loss=paid_loss, actual=value, released=value if approved else floor,
                   commands=actions_used, forecast=floor + (1 - floor) * mean(predictions) if predictions else None)


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    regimes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, law in product(draws, regimes) for row in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=DESIGNS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
