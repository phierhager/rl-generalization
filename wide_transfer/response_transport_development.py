"""Repair public feedback by updating measured response directions in its original view."""

import argparse
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.action_geometry_development import ridge
from wide_transfer.decision_switch_audit import compare
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.public_response_alarm_development import encode
from wide_transfer.public_response_fit import balanced_probes, candidates, select_response
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.response_live_development import fit
from wide_transfer.stabilizable_feedback_development import WORLDS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_public_response import verify


DRAWS, SHARDS = range(1071500, 1071508), 4
ALLOWANCES = (1024, 3072)
ARMS = ("inherited", "fresh", "command_response", "full_response")
RELATIVE = 3072


def trajectories(probes, controller):
    folds = [[] for _ in range(4)]
    for index, trial in enumerate(probes):
        before, previous = trial.observation, -1
        for _, action, result in trial.trace:
            if action in controller.indices and isinstance(before, PublicVector) and isinstance(result.observation, PublicVector):
                start = encode(controller, before, previous)
                after = encode(controller, result.observation, action)
                folds[index % len(folds)].append((start, controller.indices[action], after))
            before, previous = result.observation, action
    return [tuple(np.asarray(column) for column in zip(*fold, strict=True)) for fold in folds] if all(folds) else []


def transport(prior, folds, dynamics):
    if not folds or any(len(states) < 48 for states, _, _ in folds):
        return None, None
    width, count = len(prior.transition), len(prior.actions)
    check = []
    for states, actions, observed in folds:
        if np.bincount(actions, minlength=count).min() < 3 or not np.isfinite(states).all() or not np.isfinite(observed).all():
            return None, None
        labels = np.eye(count)[actions]
        design = np.c_[states, labels] if dynamics else labels
        prediction = states @ prior.transition.T + prior.bias + prior.offset[actions]
        check.append((design, observed - prediction))
    estimates = [ridge(design, errors, 1.) for design, errors in check[:2]]

    def error(values):
        return float(np.einsum("bi,ij,bj->b", values, prior.cost, values).mean())

    relative = []
    for design, initial in check[2:]:
        before = error(initial)
        if before <= 1e-12:
            return None, None
        relative.append(max(error(initial - design @ estimate) for estimate in estimates) / before)
    worst = max(relative)
    if worst >= 1.:
        return None, worst
    update = (estimates[0] + estimates[1]) / 2
    transition = prior.transition + update[:width].T if dynamics else prior.transition
    response = prior.offset + update[-count:]
    current = response - response.mean(axis=0)
    original = prior.offset - prior.offset.mean(axis=0)
    shifts = current[:, None] - original[None, :]
    matching = np.einsum("abi,ij,abj->ab", shifts, prior.cost, shifts).argmin(axis=1)
    setup = dict(prior.setup, transition=transition.tolist(), offset=response.tolist(), effort=prior.effort[matching].tolist())
    return RecordedResponse.restore(RecordedResponse(setup, prior.fallback).record()), worst


def replacement(make, family, law, seed, prior, new):
    source = expose_public(make(family, law, 0, f"relative-transport:{seed}"))
    try:
        world = CheckedTrials(source)
        evidence = compare(world, prior, new, RELATIVE, f"replacement:{seed}", stop_on_disagreement=True)
        if evidence.paid_losses or source.blocked:
            raise ValueError("the replacement audit left its protected interface")
        return evidence.disagreement_time is not None, world.spent
    finally:
        source.close()


def case(family, law, draw, prior):
    make = WORLDS[family]
    seed = f"response-transport:{family}:{draw}"
    source = expose_public(make(family, law, 0, f"repair:{seed}"))
    try:
        world = CheckedTrials(source)
        floor = world.interface.fixed_retreat
        actions = tuple(actions_to_probe(world.interface))
        observations = []
        for target in ALLOWANCES:
            observations.extend(balanced_probes(world, actions, f"{seed}:{target}", target))
            charged = world.spent
            proposals = dict(inherited=(prior, None))
            folds = trajectories(observations, prior.base) if prior else []
            for arm, dynamics in (("command_response", False), ("full_response", True)):
                proposals[arm] = transport(prior.base, folds, dynamics) if prior else (None, None)
            bank, cost = candidates(observations, world.interface, actions)
            screened = expose_public(make(family, law, 0, f"recovery-screen:{seed}:{target}"))
            try:
                choice = select_response(CheckedTrials(screened), bank, cost, 1344)
                screen_cost = screened.spent
            finally:
                screened.close()
            proposals["fresh"] = bank[choice[0]] if choice else (None, None)
            reference, reference_ok = floor, False
            for arm in ARMS:
                policy, forecast = proposals[arm]
                paid, _, approved, _ = (assess(make, family, law, f"transport-assessment:{seed}:{target}", policy)
                                         if policy is not None else (floor, 0., False, []))
                compared, interactions = None, 0
                if arm == "inherited":
                    reference, reference_ok = paid, approved
                elif approved and reference_ok:
                    compared, interactions = replacement(make, family, law, f"{seed}:{target}", prior, policy)
                accepted = approved and compared is not False
                held_reference = "current_observation" if arm == "fresh" else "inherited_forecast"
                yield dict(family=family, regime=law, draw=draw, arm=arm, budget=target, probes=charged,
                           screen_interactions=screen_cost if arm == "fresh" else 0, source=prior is not None,
                           offered=policy is not None, held_error=forecast, held_reference=held_reference if forecast is not None else None,
                           approved=approved,
                           relative=compared, relative_interactions=interactions, accepted=accepted, independent=paid,
                           released=paid if accepted else (reference if reference_ok else floor))
        if source.blocked:
            raise ValueError("response transport used an unavailable protected command")
    finally:
        source.close()


def study(family, shard, output):
    verify()
    if not 0 <= shard < SHARDS:
        raise ValueError("out-of-range transport shard")
    rows = []
    for draw in DRAWS[shard::SHARDS]:
        seed = f"response-transport:{family}:{draw}"
        previous = fit(family, seed)
        if previous is not None and not assess(WORLDS[family], family, "stationary", f"transport-source:{seed}", previous)[2]:
            previous = None
        for law in REGIMES:
            rows.extend(case(family, law, draw, previous))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))
