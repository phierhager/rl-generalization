"""Test feedback objectives conditioned on public directions the commands do not move."""

import argparse
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.action_geometry_development import ridge
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.public_response_alarm_development import encode
from wide_transfer.public_response_fit import balanced_probes
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.response_live_development import fit
from wide_transfer.response_transport_development import replacement
from wide_transfer.stabilizable_feedback_development import WORLDS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_public_response import verify


DRAWS, SHARDS = range(1072100, 1072108), 4
ARMS = ("inherited", "reachable_target", "context_target")
PROBES = 2048


def held_effects(controller, probes, depth):
    rows = []
    for index, trial in enumerate(probes):
        if index % 4 < 2 or len(trial.trace) < depth or not isinstance(trial.observation, PublicVector):
            continue
        prefix = trial.trace[:depth]
        actions = [action for _, action, result in prefix if action in controller.indices
                   and isinstance(result.observation, PublicVector)]
        if len(actions) != depth:
            continue
        start = encode(controller, trial.observation, -1)
        finish = encode(controller, prefix[-1][2].observation, actions[-1])
        rows.append((start, [controller.indices[action] for action in actions], finish - start))
    if len(rows) < 64:
        return None
    states, commands, changes = (np.asarray(values) for values in zip(*rows, strict=True))
    count = len(controller.actions)
    labels = np.eye(count)[commands]
    if labels.sum(axis=0).min() < 3:
        return None
    fit = ridge(np.c_[states, labels.reshape(len(states), -1)], changes, 1.)[-count * depth:]
    effects = fit.reshape(depth, count, -1)
    return (effects - effects.mean(axis=1, keepdims=True)).reshape(count * depth, -1)


def alignment(controller, probes):
    transition = controller.transition
    effects = (controller.offset - controller.offset.mean(axis=0)).T
    span = np.column_stack((effects, transition @ effects, transition @ transition @ effects))
    vectors, singular, _ = np.linalg.svd(span, full_matrices=True)
    if not len(singular) or singular[0] <= 1e-8:
        return None
    dimension = int(np.sum(singular > .08 * singular[0]))
    moving, stable = vectors[:, :dimension], vectors[:, dimension:]
    if not stable.shape[1]:
        return None
    for depth in (1, 2, 3):
        response = held_effects(controller, probes, depth)
        if response is None:
            return None
        moving_effect = np.linalg.norm(response @ moving)
        if moving_effect <= 1e-8 or np.linalg.norm(response @ stable) > .30 * moving_effect:
            return None
    return moving, stable


def residual_transform(controller, probes, moving, stable):
    states = np.asarray([encode(controller, trial.observation, -1) for trial in probes
                         if isinstance(trial.observation, PublicVector)])
    if len(states) < 64 or not np.isfinite(states).all():
        return None, None
    observed = (states - controller.goal) @ moving
    context = (states - controller.goal) @ stable
    folds = [slice(index, None, 4) for index in range(4)]
    models = [ridge(context[fold], observed[fold], .2) for fold in folds[:2]]
    losses = []
    for fold in folds[2:]:
        plain = float(np.square(observed[fold]).mean())
        if plain <= 1e-9:
            return None, None
        losses.append(max(float(np.square(observed[fold] - context[fold] @ model).mean()) for model in models) / plain)
    loss = max(losses)
    residual = moving - stable @ ((models[0] + models[1]) / 2)
    return residual if loss <= .85 else None, loss


def with_cost(controller, moving, residual):
    weight = moving.T @ controller.cost @ moving
    cost = residual @ weight @ residual.T
    setup = dict(controller.setup, cost=cost.tolist())
    return RecordedResponse.restore(RecordedResponse(setup, controller.fallback).record())


def case(family, law, draw, original):
    make = WORLDS[family]
    seed = f"response-context-target:{family}:{draw}"
    paid_seed = f"check-context:{seed}:{law}"
    source = expose_public(make(family, law, 0, f"context-probes:{seed}"))
    try:
        world = CheckedTrials(source)
        floor = world.interface.fixed_retreat
        actions = tuple(actions_to_probe(world.interface))
        probes = balanced_probes(world, actions, seed, PROBES) if original else ()
        axes = alignment(original.base, probes) if probes else None
        held_loss = None
        policies = {"inherited": original}
        if axes is not None:
            moving, stable = axes
            contextual, held_loss = residual_transform(original.base, probes, moving, stable)
            policies["reachable_target"] = with_cost(original.base, moving, moving)
            if contextual is not None:
                policies["context_target"] = with_cost(original.base, moving, contextual)
        if source.blocked:
            raise ValueError("the representation probe used an unavailable command")
        charged = world.spent
    finally:
        source.close()
    reference, reference_ok = floor, False
    for arm in ARMS:
        policy = policies.get(arm)
        paid, _, approved, _ = assess(make, family, law, paid_seed, policy) if policy is not None else (floor, 0., False, [])
        compared, cost_used = None, 0
        if arm == "inherited":
            reference, reference_ok = paid, approved
        elif approved and reference_ok:
            compared, cost_used = replacement(make, family, law, paid_seed, original, policy)
        accepted = approved and compared is not False
        yield dict(family=family, regime=law, draw=draw, arm=arm, fitted=original is not None, probes=charged,
                   separated_directions=axes is not None, held_target_error=held_loss, offered=policy is not None,
                   approved=approved, relative=compared, relative_interactions=cost_used, accepted=accepted,
                   independent=paid, released=paid if accepted else (reference if reference_ok else floor))


def study(family, shard, output):
    verify()
    if not 0 <= shard < SHARDS:
        raise ValueError("out-of-range contextual target shard")
    rows = []
    for draw in DRAWS[shard::SHARDS]:
        original = fit(family, f"response-context-target:{family}:{draw}")
        for law in REGIMES:
            rows.extend(case(family, law, draw, original))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
