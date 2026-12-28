"""Test whether observed history identifies control directions hidden from a single readout."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.core import episode, select
from wide_transfer.direct_feedback_development import INITIAL, measure
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.local_dynamics_geometry_development import independent_value
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.span_checked_feedback_development import (
    EFFORTS, PROBE_STEPS, REGIMES, WORLDS, CircularReadout, LocalFit, Readout, WindowFeedback, collect,
)
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("ordinary", "instant", "observation_history", "action_history", "shuffled_history")
DRAWS = range(1059300, 1059308)
SHARDS = 4
SMOKE = 1059360


class History:
    def __init__(self, mode, circular, commands):
        self.mode = mode
        self.circular = circular if circular.pairs else None
        self.commands = np.vstack((commands, np.zeros(commands.shape[1])))

    @property
    def has_observation_history(self):
        return self.mode in ("observation_history", "action_history", "shuffled_history")

    def positions(self, observed):
        return self.circular.encode(observed) if self.circular else observed

    def encode(self, current, previous, command):
        position = self.positions(current)
        fields = [position]
        if self.has_observation_history:
            difference = position - self.positions(previous)
            if self.circular:
                angular = difference[..., -len(self.circular.pairs):]
                angular[...] = (angular + np.pi) % (2 * np.pi) - np.pi
            fields.append(difference)
        if self.mode == "action_history":
            fields.append(np.broadcast_to(self.commands[command], (*position.shape[:-1], self.commands.shape[1])))
        return np.concatenate(fields, axis=-1)


def collect_history(trials, actions, width):
    groups = [[] for _ in range(4)]
    index = {action: i for i, action in enumerate(actions)}
    for number, trial in enumerate(trials):
        before, last_command = trial.observation, -1
        for age, (_, action, outcome) in enumerate(trial.trace):
            after = outcome.observation
            if action in index and isinstance(before, PublicVector) and isinstance(after, PublicVector):
                old = before.public[:width]
                prior = old - before.public[width:]
                groups[number % len(groups)].append((old, prior, last_command, index[action], after.public[:width], age))
            last_command = index.get(action, -1)
            before = after
    if min(map(len, groups)) < 64:
        return ()
    return [tuple(np.asarray(col) for col in zip(*group, strict=True)) for group in groups]


def fit_input(groups, transform):
    encoded = []
    for fold, (first, earlier, previous, action, following, age) in enumerate(groups):
        if fold < 2 and transform.mode == "shuffled_history":
            earlier = first - np.roll(first - earlier, 1, axis=0)
        encoded.append((transform.encode(first, earlier, previous), action,
                        transform.encode(following, first, action), age))
    return encoded


def forecast_current(model, held, width):
    first, action, actual, age = held
    used = age < model.ages
    first, action, actual = first[used], action[used], actual[used]
    features = model.readout.encode(first)
    estimate = features @ model.transition.T + model.bias + model.offset[action]
    predicted = model.readout.center + (estimate @ model.readout.basis.T) * model.readout.scale
    baseline = float(np.square(first[:, :width] - actual[:, :width]).mean())
    return float(np.square(predicted[:, :width] - actual[:, :width]).mean()) / baseline if baseline > 1e-12 else None


def models(groups, static, resets, commands):
    circular = CircularReadout(np.vstack([part[0] for part in static[:2]]), static[2][0], resets)
    learned = {}
    for name in ARMS[1:]:
        transform = History(name, circular, commands)
        measures = transform.encode(resets, resets, -1)
        encoded = fit_input(groups, transform)
        readout = Readout(np.vstack([part[0] for part in encoded[:2]]), measures, .005)
        widths = len(transform.positions(resets[0]))
        for ages in (1, 2, PROBE_STEPS):
            if not readout.basis.shape[1]:
                break
            candidate = LocalFit(encoded, readout, commands, ages)
            forecast = forecast_current(candidate, encoded[-1], widths)
            if candidate.supported() and forecast is not None and forecast < .80:
                learned[name] = (transform, candidate, forecast)
                break
    return learned, len(circular.pairs)


class HistoryFeedback(WindowFeedback):
    representation = Representation(last_action=True)

    def __init__(self, model, transform, actions, fallback, effort):
        super().__init__(model, actions, fallback, effort)
        self.transform = transform
        self.action_index = {action: i for i, action in enumerate(actions)}

    def action(self, context, remaining, abort=False):
        observation, previous = context
        if abort or remaining <= 1 or not isinstance(observation, PublicVector):
            return self.fallback
        current, delta = np.split(observation.public, 2)
        readout = self.transform.encode(current, current - delta, self.action_index.get(previous, -1))
        token = PublicVector(int(observation), np.r_[readout, np.zeros_like(readout)])
        return super().action((token,), remaining)


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"history-span-feedback:{family}:{draw}"
    environment = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        floor, fallback = interface.fixed_retreat, interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        fit = ReplanningFit(interface, f"learning:{seed}", floor, previous={}, archives={})
        fit.advance(world, INITIAL, INITIAL)
        geometry = measure(world, fit, actions, seed)
        rng, pulses = Random(f"span-pulses:{seed}"), []
        while world.spent + PROBE_STEPS + 2 <= BUDGET.fit:
            commands = ContextPulse(tuple(rng.choices(actions, k=PROBE_STEPS)), interface.horizon, fallback)
            trial = episode(world, BUDGET.fit, commands)
            pulses.append(trial)
            learn_trial(fit, trial, fallback)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        if world.spent != BUDGET.fit or environment.blocked:
            raise ValueError("the history study violated the shared fit budget or command envelope")
        common = build_bank(fit)
        fitted, pairs = {}, 0
        if geometry is not None:
            width = len(geometry.center) // 2
            groups = collect_history(pulses, actions, width)
            static = collect(pulses, actions, width)
            resets = np.asarray([t.observation.public[:width] for t in pulses if isinstance(t.observation, PublicVector)])
            if groups and static and len(resets) >= 32 and np.isfinite(resets).all():
                fitted, pairs = models(groups, static, resets, geometry.commands)
    finally:
        environment.close()

    for arm in ARMS:
        bank, candidates = common.copy(), {}
        transform, model, forecast = fitted.get(arm, (None, None, None))
        for index, effort in enumerate(EFFORTS):
            name = f"history_feedback_{index}"
            bank[name] = common["compact"]
            if model is not None:
                try:
                    policy = HistoryFeedback(model, transform, actions, fallback, effort)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                bank[name] = candidates[name] = DeadlineController(policy)
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            if screening.blocked:
                raise ValueError("a history proposal exceeded the protected command catalogue")
        finally:
            screening.close()
        reward, _, approved, trials = assess(make, family, mode, seed, bank[selected])
        nominated = max(sorted(candidates), key=lambda name: independent_value(make, family, mode, seed, candidates[name], "rank", 8),
                        default=None)
        bank_value = independent_value(make, family, mode, seed, candidates[nominated], "validate", 16) if nominated else floor
        yield dict(family=family, regime=mode, draw=draw, arm=arm, pairs=pairs, ages=model.ages if model else 0,
                   rank=model.rank if model else 0, forecast=forecast, offered=len(candidates), selected=selected in candidates,
                   approved=approved, observed=reward, released=reward if approved else floor, bank_value=bank_value,
                   paid_loss=any(trial.returned < floor for trial in trials))


def study(family, shard, output, smoke):
    modes = ("observation",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for mode, draw in product(modes, draws) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        forecasts = [row["forecast"] for row in group if row["forecast"] is not None]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), forecast=mean(forecasts) if forecasts else None,
                          **{key: sum(row[key] for row in group) for key in ("selected", "approved", "paid_loss")},
                          **{key: mean(row[key] for row in group) for key in ("pairs", "ages", "rank", "offered", "released", "bank_value")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "history-span-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
