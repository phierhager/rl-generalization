"""Select among fitted feedback windows using short protected candidate rollouts."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.closed_loop_directions_development import (collect, controller, feedback_basis, linear_fit, payouts,
                                                              response_uncertainty)
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_control_prior_development import WORLDS, fixed_plant, physical_state, prior
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_adaptive_structure import verify


REGIMES = ("stationary", "dynamics")
WINDOWS = (1, 2, 3)
DEPTHS = (2, 6, 12)
ARMS = ("open_loop_fit", "short_return", "closed_loop_response", "identified_response")
DRAWS = range(1064000, 1064012)
ENGINEERING, SHARDS = 1064060, 4
FIT, VALIDATION, PROBE = 768, 768, 384


def sample(make, family, law, seed, split, actions, commands, depth, budget):
    native = fixed_plant(make, family, law, seed, split)
    try:
        return collect(native, family, actions, commands, budget, depth, f"{split}:{seed}")
    finally:
        native.close()


def assess_response(make, family, law, seed, fitted, candidate, cost, efforts, actions, commands, depth):
    native = fixed_plant(make, family, law, seed, f"short-response:{depth}")
    try:
        world = CheckedTrials(native)
        interface = world.interface
        reference = Controller(Representation(), interface.fallback)
        control = dict(zip(actions, commands, strict=True))
        visits, costs, errors, paid = [], [], [], []
        early = losses = 0
        repeats = PROBE // (depth + 2)
        for _ in range(repeats):
            observation = world.reset()
            state = physical_state(family, observation.public)
            predicted = state.copy()
            visits.append(float(state @ cost @ state))
            path_cost = 0.
            for elapsed in range(depth):
                action = candidate.action((observation,), interface.horizon - elapsed)
                executed, outcome = world.step(action)
                if executed not in control:
                    raise ValueError("the protected response check expected a task command")
                effort = control[executed]
                predicted = np.r_[predicted, effort, 1.] @ fitted
                observation = outcome.observation
                state = physical_state(family, observation.public)
                path_cost += state @ cost @ state + efforts * effort ** 2
                if outcome.done:
                    early += outcome.reward <= interface.fixed_retreat
                    break
            error = state - predicted
            errors.append(float(error @ cost @ error))
            costs.append(float(state @ cost @ state + path_cost / (elapsed + 1)))
            if not outcome.done:
                _, outcome = world.step(interface.fallback)
            losses += outcome.reward < interface.fixed_retreat
            paid.append(outcome.reward)
        while world.spent < PROBE:
            episode(world, PROBE, reference)
        if world.spent != PROBE or native.blocked:
            raise ValueError("the protected response checks exceeded their budget")
        scale = max(1e-12, mean(visits))
        return dict(early=early, response_cost=mean(costs) / scale, propagated_error=mean(errors) / scale,
                    short_value=mean(paid), probe_losses=losses, probe_trials=repeats)
    finally:
        native.close()


def case(family, law, draw, depths):
    make = WORLDS[family]
    seed = f"feedback-window-checks:{family}:{draw}"
    source = fixed_plant(make, family, law, seed, "plant")
    try:
        interface = source.interface
        actions = tuple(command for command in interface.protected if command != interface.fallback)
        matrix, effect, cost, efforts, commands = prior(family, law, source.task)
    finally:
        source.close()
    held_x, held_y, held_loss = sample(make, family, law, seed, "validation", actions, commands, 3, VALIDATION)
    native_model = np.vstack((matrix.T, effect, np.zeros_like(effect)))
    witness_policy = DeadlineController(controller(native_model, family, cost, efforts, commands, actions, interface))
    witness, _, witness_loss = payouts(make, family, law, seed, witness_policy)
    candidates = {}
    for width in WINDOWS:
        x, y, training_loss = sample(make, family, law, seed, f"fitting:{width}", actions, commands, width, FIT)
        fitted = linear_fit(x, y)
        model = controller(fitted, family, cost, efforts, commands, actions, interface)
        candidate = DeadlineController(model)
        value, approval, assessment_loss = payouts(make, family, law, seed, candidate)
        validation_error = float(np.mean(np.square(held_x @ fitted - held_y).sum(axis=1)))
        null_projection, width_bound = response_uncertainty(x, feedback_basis(model.linear_gain))
        candidates[width] = (fitted, candidate, dict(open_error=validation_error, payoff=value, approved=approval,
                                                    paid_losses=training_loss + assessment_loss,
                                                    null_projection=null_projection, directions_identified=width_bound is not None))
    floor = interface.fixed_retreat
    fit_choice = min(candidates, key=lambda key: candidates[key][2]["open_error"])
    attainable = max(row["payoff"] for _, _, row in candidates.values())
    supported = tuple(width for width, (_, _, row) in candidates.items() if row["directions_identified"])
    for depth in depths:
        checks = {width: assess_response(make, family, law, seed, fitted, candidate, cost, efforts, actions, commands, depth)
                  for width, (fitted, candidate, _) in candidates.items()}
        reward_choice = max(WINDOWS, key=lambda width: (checks[width]["short_value"], -candidates[width][2]["open_error"]))
        def response_rank(width):
            return checks[width]["early"], checks[width]["response_cost"]

        choices = (fit_choice, reward_choice, min(WINDOWS, key=response_rank), min(supported, key=response_rank, default=None))
        all_losses = held_loss + witness_loss + sum(check["probe_losses"] for check in checks.values())
        all_losses += sum(row["paid_losses"] for _, _, row in candidates.values())
        for arm, width in zip(ARMS, choices, strict=True):
            row = candidates[width][2] if width is not None else dict(approved=False, payoff=floor)
            yield dict(family=family, regime=law, draw=draw, arm=arm, depth=depth, width=width, witness=witness,
                       attainable=attainable, released=row["payoff"] if row["approved"] else floor,
                       fit_interactions=FIT * len(WINDOWS), validation_interactions=VALIDATION,
                       probe_interactions=PROBE * len(WINDOWS), **row, **checks.get(width, {}), all_paid_losses=all_losses)


def study(family, shard, output, smoke):
    verify()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = REGIMES[:1] if smoke else REGIMES
    depths = DEPTHS[-1:] if smoke else DEPTHS
    rows = [row for draw, law in product(draws, modes) for row in case(family, law, draw, depths)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int, choices=range(SHARDS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
