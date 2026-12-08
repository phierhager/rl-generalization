"""Compare forecast error budgets on the trajectories proposed by each repair."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.public_response_alarm_development import encode
from wide_transfer.public_response_fit import balanced_probes
from wide_transfer.response_live_development import fit
from wide_transfer.response_transport_development import trajectories, transport
from wide_transfer.stabilizable_feedback_development import WORLDS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_public_response import verify


DRAWS, SHARDS = range(1073200, 1073208), 4
DEPTHS, PREFIX_RESETS, PROBES = (4, 12, 24), 24, 2048


def predicted(controller, state, action):
    return controller.transition @ state + controller.offset[controller.indices[action]] + controller.bias


def potential(controller, state):
    residual = state - controller.goal
    return float(residual @ controller.cost @ residual)


def prefix_trial(make, family, law, seed, policy, alternative, support, scale):
    source = expose_public(make(family, law, 0, f"closed-loop-error:{seed}"))
    try:
        world = CheckedTrials(source)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        cap = min(horizon - 1, max(DEPTHS))
        model = policy.base
        token = world.reset()
        context = policy.representation.start(token)
        costs, overruns, errors, distances, disagreement = [], [], [], [], []
        for step in range(cap):
            chosen = policy.action(context, horizon - step)
            executed, outcome = world.step(chosen)
            if executed not in model.indices or not isinstance(token, PublicVector) or not isinstance(outcome.observation, PublicVector):
                break
            state = encode(model, token, context[1])
            observed = encode(model, outcome.observation, executed)
            forecast = predicted(model, state, executed)
            estimated = potential(model, forecast)
            costs.append(estimated)
            overruns.append(max(0., potential(model, observed) - estimated))
            errors.append(float(np.linalg.norm(observed - forecast)))
            anchored = support[model.indices[executed]]
            distances.append(float(np.linalg.norm((anchored - state) / scale, axis=1).min()))
            disagreement.append(float(np.linalg.norm(predicted(alternative.base, state, executed) - forecast)))
            token = outcome.observation
            context = policy.representation.advance(context, executed, token)
            if outcome.done:
                break
        if not outcome.done:
            world.step(fallback)
        world.truncate()
        if source.blocked:
            raise ValueError("a protected error probe requested a command outside its interface")
        return {depth: tuple(sum(values[:depth]) for values in (costs, overruns, errors, distances, disagreement))
                if len(costs) >= depth else None for depth in DEPTHS}
    finally:
        source.close()


def prefix(make, family, law, seed, policy, alternative, support, scale):
    return [prefix_trial(make, family, law, f"{seed}:{reset}", policy, alternative, support, scale)
            for reset in range(PREFIX_RESETS)]


def case(family, law, draw, prior):
    seed = f"response-error-budget:{family}:{draw}:{law}"
    make = WORLDS[family]
    source = expose_public(make(family, law, 0, f"error-budget-fit:{seed}"))
    try:
        world = CheckedTrials(source)
        actions = tuple(actions_to_probe(world.interface))
        probe = balanced_probes(world, actions, seed, PROBES) if prior else ()
        folds = trajectories(probe, prior.base) if prior else ()
        candidates = {name: transport(prior.base, folds, dynamics) if prior else (None, None)
                      for name, dynamics in (("command_response", False), ("full_response", True))}
        floor = world.interface.fixed_retreat
    finally:
        source.close()
    if prior is not None and all(policy is not None for policy, _ in candidates.values()):
        states = np.concatenate([group[0] for group in folds])
        commands = np.concatenate([group[1] for group in folds])
        support = {i: states[commands == i] for i in range(len(actions))}
        scale = np.maximum(np.std(states, axis=0), .035)
        reference = prefix(make, family, law, seed, prior, prior, support, scale)
        old_value = assess(make, family, law, f"value:{seed}", prior)[0]
    else:
        reference, support, scale, old_value = [], None, None, None

    for name, (policy, forecast_error) in candidates.items():
        other = next(p for key, (p, _) in candidates.items() if key != name)
        pair = policy is not None and other is not None
        new_value = assess(make, family, law, f"value:{seed}", policy)[0] if pair else None
        checked = prefix(make, family, law, seed, policy, other, support, scale) if pair else []
        for depth in DEPTHS:
            samples = sum(row[depth] is not None for row in checked)
            previous_samples = sum(row[depth] is not None for row in reference)
            common = [(candidate[depth], original[depth]) for candidate, original in zip(checked, reference, strict=True)
                      if candidate[depth] is not None and original[depth] is not None]
            margin = error = coverage = disagreement = ratio = budget = None
            if len(common) >= 4:
                cost, budget, error, coverage, disagreement = (mean(values) for values in zip(*(c for c, _ in common), strict=True))
                margin = mean(original[0] for _, original in common) - cost
                ratio = budget / margin if margin > 1e-8 else None
            yield dict(family=family, regime=law, draw=draw, arm=name, depth=depth, offered=policy is not None, paired=pair,
                       samples=samples, previous_samples=previous_samples, paired_samples=len(common), floor=floor, forecast_error=forecast_error,
                       margin=margin, budget=budget, risk_ratio=ratio, raw_error=error, coverage_distance=coverage,
                       disagreement=disagreement, old_value=old_value, new_value=new_value)


def study(family, shard, output):
    verify()
    if not 0 <= shard < SHARDS:
        raise ValueError("out-of-range response error budget shard")
    rows = []
    for draw in DRAWS[shard::SHARDS]:
        prior = fit(family, f"response-error-budget:{family}:{draw}")
        for law in REGIMES:
            rows.extend(case(family, law, draw, prior))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))
