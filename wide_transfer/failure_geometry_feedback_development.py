"""Use independently checked early failure observations to shape local feedback."""

import argparse
from copy import copy
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.action_geometry_development import ridge
from wide_transfer.core import episode, select
from wide_transfer.direct_feedback_development import INITIAL, measure
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.history_span_feedback_development import History, HistoryFeedback, collect_history, fit_input, forecast_current
from wide_transfer.local_dynamics_geometry_development import independent_value
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.span_checked_feedback_development import (
    EFFORTS, PROBE_STEPS, REGIMES, WORLDS, CircularReadout, LocalFit, Readout, collect,
)
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("ordinary", "instant_reset", "instant_failure", "history_reset", "history_failure")
DRAWS = range(1059500, 1059508)
SHARDS = 4
SMOKE = 1059560
EXCURSION = 12


def probes(world, fit, actions, rng, steps, deadline):
    interface = world.interface
    steps = min(steps, interface.horizon - 1)
    trials = []
    while world.spent + steps + 2 <= deadline:
        pulse = ContextPulse(tuple(rng.choices(actions, k=steps)), interface.horizon, interface.fallback)
        trial = episode(world, deadline, pulse)
        trials.append(trial)
        learn_trial(fit, trial, interface.fallback)
    return trials


def estimate(groups, resets, circular, commands, name):
    transform = History(name, circular, commands)
    encoded = fit_input(groups, transform)
    represented = transform.encode(resets, resets, -1)
    readout = Readout(np.vstack([part[0] for part in encoded[:2]]), represented, .005)
    if not readout.basis.shape[1]:
        return None
    width = len(transform.positions(resets[0]))
    for ages in (1, 2, PROBE_STEPS):
        model = LocalFit(encoded, readout, commands, ages)
        held_error = forecast_current(model, encoded[-1], width)
        if model.supported() and held_error is not None and held_error < .80:
            return transform, model, held_error
    return None


def failure_samples(trials, actions, transform, model, width, horizon, floor):
    groups, index = [[] for _ in range(4)], {action: i for i, action in enumerate(actions)}
    for episode_index, trial in enumerate(trials):
        before = trial.observation
        for age, (_, action, result) in enumerate(trial.trace):
            observed = result.observation
            if (action in index and age < horizon - 2
                    and isinstance(before, PublicVector) and isinstance(observed, PublicVector)):
                command = index[action]
                state = transform.encode(observed.public[:width], before.public[:width], command)
                failed = result.done and result.reward == floor
                groups[episode_index % len(groups)].append((model.readout.encode(state), command, (age + 1) / EXCURSION, failed))
            before = observed
    return groups


def failure_cost(groups, model):
    if min(sum(row[-1] for row in group) for group in groups) < 6:
        return None, None
    width = model.readout.basis.shape[1]
    row, column = np.triu_indices(width)

    def design(samples):
        state, action, age, failed = (np.asarray(values) for values in zip(*samples, strict=True))
        state = np.clip(state, -5, 5)
        baseline = np.column_stack((np.ones(len(state)), age, age**2, model.commands[action]))
        effects = state[:, row] * state[:, column]
        return baseline, np.column_stack((baseline, effects)), failed.astype(float)

    fits, ratios = [], []
    for training, validation in ((0, 2), (1, 3)):
        baseline, with_state, observed = design(groups[training])
        reduced = ridge(baseline, observed, .5)
        estimated = ridge(with_state, observed, .5)
        held_baseline, held_state, actual = design(groups[validation])
        reduced_error = float(np.square(np.clip(held_baseline @ reduced, 0, 1) - actual).mean())
        extra_error = float(np.square(np.clip(held_state @ estimated, 0, 1) - actual).mean())
        ratios.append(extra_error / reduced_error if reduced_error > 1e-12 else float("inf"))
        half = np.zeros((width, width))
        half[row, column] = estimated[-len(row):]
        fits.append((half + half.T) / 2)
    error = max(ratios)
    if error > .90 or np.sum(fits[0] * fits[1]) <= 0:
        return None, error if np.isfinite(error) else None
    values, directions = np.linalg.eigh((fits[0] + fits[1]) / 2)
    positive = np.maximum(values, 0.)
    if positive.sum() <= 1e-12:
        return None, error
    fitted = (directions * positive) @ directions.T
    base = model.readout.cost
    return .25 * base + .75 * fitted * np.trace(base) / np.trace(fitted), error


def trial_banks(family, mode, seed):
    make = WORLDS[family]
    environment = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        horizon, floor, fallback = interface.horizon, interface.fixed_retreat, interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        fit = ReplanningFit(interface, f"learning:{seed}", floor, previous={}, archives={})
        fit.advance(world, INITIAL, INITIAL)
        geometry = measure(world, fit, actions, seed)
        rng = Random(f"failure-excursions:{seed}")
        deadline = world.spent + (BUDGET.fit - world.spent) // 2
        short = probes(world, fit, actions, rng, PROBE_STEPS, deadline)
        long = probes(world, fit, actions, rng, EXCURSION, BUDGET.fit)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        if world.spent != BUDGET.fit or environment.blocked:
            raise ValueError("the comparison exceeded the shared fitting budget or command envelope")
        return build_bank(fit), interface, geometry, actions, short, long
    finally:
        environment.close()


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"failure-geometry:{family}:{draw}"
    standard, interface, geometry, actions, short, long = trial_banks(family, mode, seed)
    horizon, floor, fallback = interface.horizon, interface.fixed_retreat, interface.fallback
    fitted, failure_count = {}, 0
    if geometry is not None:
        width = len(geometry.center) // 2
        instantaneous = collect(short, actions, width)
        temporal = collect_history(short, actions, width)
        resets = np.asarray([trial.observation.public[:width] for trial in short if isinstance(trial.observation, PublicVector)])
        if instantaneous and temporal and len(resets) >= 32 and np.isfinite(resets).all():
            circular = CircularReadout(np.vstack([fold[0] for fold in instantaneous[:2]]), instantaneous[2][0], resets)
            for tag, readout in (("instant", "instant"), ("history", "action_history")):
                captured = estimate(temporal, resets, circular, geometry.commands, readout)
                if captured is None:
                    continue
                transform, model, held = captured
                samples = failure_samples(long, actions, transform, model, width, horizon, floor)
                failure_count = sum(row[-1] for fold in samples for row in fold)
                cost, residual = failure_cost(samples, model)
                fitted[f"{tag}_reset"] = transform, model, held, residual
                if cost is not None:
                    shaped = copy(model)
                    shaped.readout = copy(model.readout)
                    shaped.readout.cost = cost
                    fitted[f"{tag}_failure"] = transform, shaped, held, residual

    for arm in ARMS:
        transform, model, dynamics_error, failure_error = fitted.get(arm, (None, None, None, None))
        bank, offered = standard.copy(), {}
        for index, effort in enumerate(EFFORTS):
            name = f"failure_controller_{index}"
            bank[name] = standard["compact"]
            if model is not None:
                try:
                    predictor = HistoryFeedback(model, transform, actions, fallback, effort)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                bank[name] = offered[name] = DeadlineController(predictor)
        screen = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
            if screen.blocked:
                raise ValueError("the compared models left the protected command catalogue")
        finally:
            screen.close()
        reward, _, certified, trials = assess(make, family, mode, seed, bank[selected])
        nominated = max(sorted(offered), key=lambda name: independent_value(make, family, mode, seed, offered[name], "rank", 8),
                        default=None)
        validation = independent_value(make, family, mode, seed, offered[nominated], "validate", 16) if nominated else floor
        yield dict(family=family, regime=mode, draw=draw, arm=arm, observed_failures=failure_count,
                   dynamics_error=dynamics_error, failure_error=failure_error, shaped=arm.endswith("failure") and model is not None,
                   offered=len(offered), selected=selected in offered, certified=certified, bank_value=validation,
                   released=reward if certified else floor, paid_loss=any(t.returned < floor for t in trials))


def study(family, shard, output, smoke):
    modes = ("observation",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for mode, draw in product(modes, draws) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(row[k] for row in group) for k in ("certified", "selected", "shaped", "paid_loss")},
                          **{k: mean(row[k] for row in group) for k in ("observed_failures", "offered", "bank_value", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "failure-geometry-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
