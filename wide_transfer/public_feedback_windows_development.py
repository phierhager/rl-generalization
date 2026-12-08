"""Check feedback fitting windows using only measured public readouts and commands."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.closed_loop_directions_development import response_uncertainty
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.direct_feedback_development import INITIAL, measure
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_span_feedback_development import History, HistoryFeedback, collect_history, fit_input, forecast_current
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.span_checked_feedback_development import CircularReadout, LocalFit, Readout, WORLDS
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_adaptive_structure import verify


REGIMES = ("stationary", "dynamics", "observation")
ARMS = ("ordinary_bank", "forecast_window", "response_window", "identified_window", "relative_window")
REPRESENTATIONS = ("instant", "action_history")
AGES = (1, 2, 3)
DRAWS = range(1065000, 1065012)
ENGINEERING, SHARDS = 1065060, 4
EFFORT, PROBE_DEPTH, PROBE_BUDGET = .3, 12, 288
RELATIVE_BUDGET = 4096


def directions(model, policy, data):
    transition, effect, cost = model.transition, model.input, policy.cost
    penalty = EFFORT * np.eye(effect.shape[1]) + effect.T @ cost @ effect
    gain = np.linalg.solve(penalty, effect.T @ cost @ transition)
    target = np.vstack((np.eye(len(transition)), -gain, np.zeros(len(transition))))
    for first, actions, _, ages in data:
        active = ages < model.ages
        values = model.readout.encode(first[active])
        regressors = np.column_stack((values, model.commands[actions[active]], np.ones(len(values))))
        if len(regressors) < regressors.shape[1] or response_uncertainty(regressors, target)[1] is None:
            return False
    return True


def prepare(make, family, law, seed):
    source = expose_public(make(family, law, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(source)
        interface = world.interface
        floor, fallback = interface.fixed_retreat, interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        shared = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        shared.advance(world, INITIAL, INITIAL)
        geometry = measure(world, shared, actions, seed)
        rng, pulses = Random(f"window-probes:{seed}"), []
        while world.spent + 5 <= BUDGET.fit:
            pulse = ContextPulse(tuple(rng.choices(actions, k=3)), interface.horizon, fallback)
            trial = episode(world, BUDGET.fit, pulse)
            learn_trial(shared, trial, fallback)
            pulses.append(trial)
        shared.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        if world.spent != BUDGET.fit or source.blocked:
            raise ValueError("the measured window fit exceeded its protected limits")
        ordinary = build_bank(shared)
    finally:
        source.close()
    if geometry is None:
        return ordinary, {}, None
    width = len(geometry.center) // 2
    groups = collect_history(pulses, actions, width)
    resets = np.asarray([trial.observation.public[:width] for trial in pulses if isinstance(trial.observation, PublicVector)])
    if not groups or len(resets) < 32:
        return ordinary, {}, None
    states = np.vstack([group[0] for group in groups[:2]])
    circular = CircularReadout(states, groups[2][0], resets)
    measured = {}
    physical = Readout(circular.encode(states), circular.encode(resets), .005)
    for name in REPRESENTATIONS:
        transform = History(name, circular, geometry.commands)
        encoded = fit_input(groups, transform)
        samples = np.vstack([part[0] for part in encoded[:2]])
        reset_views = transform.encode(resets, resets, -1)
        readout = Readout(samples, reset_views, .005)
        for age in AGES:
            if not readout.basis.shape[1]:
                continue
            model = LocalFit(encoded, readout, geometry.commands, age)
            error = forecast_current(model, encoded[-1], len(transform.positions(resets[0])))
            if error is None or not np.isfinite(error):
                continue
            try:
                candidate = HistoryFeedback(model, transform, actions, fallback, EFFORT)
                supported = directions(model, candidate, encoded[:2])
            except (ValueError, np.linalg.LinAlgError):
                continue
            measured[f"{name}-{age}"] = DeadlineController(candidate), supported, error
    if not physical.basis.shape[1]:
        return ordinary, {}, None
    return ordinary, measured, (circular, physical, width)


def check(make, family, law, seed, candidate, score):
    circular, readout, width = score
    source = expose_public(make(family, law, 0, f"short-response:{seed}"))
    try:
        world = CheckedTrials(source)
        floor, fallback = world.interface.fixed_retreat, world.interface.fallback
        horizon = world.interface.horizon
        limit = min(PROBE_DEPTH, horizon - 1)
        repeats = PROBE_BUDGET // (limit + 2)
        reference = Controller(Representation(), fallback)
        first_costs, costs = [], []
        failures = losses = 0

        def loss(observation):
            state = readout.encode(circular.encode(observation.public[:width]))
            return float(state @ readout.cost @ state)

        for _ in range(repeats):
            observation = world.reset()
            first_costs.append(loss(observation))
            context = candidate.representation.start(observation)
            value = 0.
            for t in range(limit):
                command = candidate.action(context, horizon - t)
                action, outcome = world.step(command)
                context = candidate.representation.advance(context, action, outcome.observation)
                if action != fallback:
                    observation = outcome.observation
                    value += loss(observation)
                if outcome.done:
                    failures += outcome.reward <= floor and (action == fallback or t + 1 < horizon - 1)
                    break
            costs.append(loss(observation) + value / (t + 1))
            if not outcome.done:
                _, outcome = world.step(fallback)
            losses += outcome.reward < floor
        while world.spent < PROBE_BUDGET:
            episode(world, PROBE_BUDGET, reference)
        if source.blocked or world.spent != PROBE_BUDGET:
            raise ValueError("short response validation exceeded its protected limits")
        return failures, mean(costs) / max(mean(first_costs), 1e-12), losses
    finally:
        source.close()


def case(family, law, draw):
    make = WORLDS[family]
    seed = f"public-feedback-windows:{family}:{draw}"
    ordinary, measured, score = prepare(make, family, law, seed)
    screen = expose_public(make(family, law, 0, f"ordinary-screen:{seed}"))
    try:
        floor = screen.interface.fixed_retreat
        baseline, _ = select(CheckedTrials(screen), ordinary, BUDGET.screen)
    finally:
        screen.close()
    short = {name: check(make, family, law, seed, item[0], score) for name, item in measured.items()}
    eligible = tuple(name for name, item in measured.items() if item[1])

    def response(name):
        return short[name][:2]

    choices = (None, min(measured, key=lambda name: measured[name][2], default=None),
               min(measured, key=response, default=None), min(eligible, key=response, default=None))
    assessed = {}
    for name in dict.fromkeys(choices):
        policy = measured[name][0] if name is not None else ordinary[baseline]
        assessed[name] = assess(make, family, law, seed, policy)
    proposed, relative, trials, losses = choices[-1], None, 0, 0
    if proposed is not None and assessed[proposed][2]:
        if not assessed[None][2]:
            relative = proposed
        else:
            confirm = expose_public(make(family, law, 0, f"relative:{seed}"))
            try:
                evidence = compare(CheckedTrials(confirm), ordinary[baseline], measured[proposed][0],
                                   RELATIVE_BUDGET, f"compare:{seed}", stop_on_disagreement=True)
                if confirm.blocked:
                    raise ValueError("the relative feedback check exceeded the action catalogue")
                relative = proposed if evidence.disagreement_time is not None else None
                trials, losses = evidence.episodes, evidence.paid_losses
            finally:
                confirm.close()
    for arm, name in zip(ARMS, (*choices, relative), strict=True):
        value, actions, approved, _ = assessed[name]
        yield dict(family=family, regime=law, arm=arm, draw=draw, policy=name or baseline, offered=len(measured),
                   eligible=len(eligible), feedback=name is not None, approved=approved, value=value,
                   released=value if approved else floor, action_count=actions,
                   check_paid_losses=sum(row[2] for row in short.values()), probe_interactions=PROBE_BUDGET * len(short),
                   relative_trials=trials if arm == "relative_window" else 0,
                   relative_paid_losses=losses if arm == "relative_window" else 0)


def study(family, shard, output, smoke):
    verify()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = REGIMES[:1] if smoke else REGIMES
    rows = [row for draw, law in product(draws, modes) for row in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int, choices=range(SHARDS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
