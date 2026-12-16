"""Check a learned feedback objective against the best measured incumbent."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.closed_loop_directions_development import (controller, feedback_basis, linear_fit, payouts,
                                                              response_uncertainty)
from wide_transfer.core import select
from wide_transfer.decision_switch_audit import compare
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.learned_feedback_cost_development import (CONTROL, EFFORTS, FIT, REGIMES, RETURN_PROBES, collect_returns,
                                                            response_data, target_model)
from wide_transfer.local_control_prior_development import WORLDS, fixed_plant, prior
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_adaptive_structure import verify


ARMS = ("prototype", "absolute_cost", "relative_cost", "relative_interpolation")
FRACTIONS = (.25, .50, .75, 1.)
DRAWS = range(1064700, 1064712)
ENGINEERING, SHARDS = 1064760, 4
SCREEN, AUDIT = 2048, 8192


def gains(cost, effort):
    scale = float(np.trace(cost) + effort)
    return cost / scale, effort / scale


def build(make, family, law, seed):
    native = fixed_plant(make, family, law, seed, "plant")
    try:
        interface = native.interface
        actions = tuple(key for key in interface.protected if key != interface.fallback)
        commands = CONTROL[family]
        oracle_a, oracle_b, oracle_cost, oracle_effort, _ = prior(family, law, native.task)
    finally:
        native.close()
    measurements = response_data(make, family, law, seed, actions, commands)
    scales = 1. / np.maximum(np.var(measurements[-1][1], axis=0), .025)
    variance = np.var(measurements[0][0][:, :-2], axis=0)
    reset = scales * (.1 + variance / max(variance.max(), .025))
    scales /= scales.mean()
    reset /= reset.mean()
    for x, y, _ in measurements:
        fitted = linear_fit(x, y)
        typical = controller(fitted, family, np.diag(scales), .25, commands, actions, interface)
        if response_uncertainty(x, feedback_basis(typical.linear_gain))[1] is not None:
            break

    def candidate(cost, effort):
        return DeadlineController(controller(fitted, family, cost, effort, commands, actions, interface))

    specifications = [(np.diag(cost), effort) for cost, effort in product((scales, reset), EFFORTS)]
    bank = [candidate(cost, effort) for cost, effort in specifications]
    observations = collect_returns(make, family, law, seed, bank, dict(zip(actions, commands, strict=True)))
    chosen = max(range(len(bank)), key=lambda i: sum(row[2] for row in observations if row[3] == i))
    incumbent = bank[chosen]
    weights, error, rewarded = target_model(observations, interface.fixed_retreat)
    alternatives = {}
    if weights is not None:
        origin, origin_effort = gains(*specifications[chosen])
        target, target_effort = gains(np.diag(weights[:-2] + 1e-7), max(1e-7, weights[-2]))
        for fraction in FRACTIONS:
            cost = origin + fraction * (target - origin)
            effort = origin_effort + fraction * (target_effort - origin_effort)
            policy = candidate(cost, effort)
            if response_uncertainty(x, feedback_basis(policy.base.linear_gain))[1] is not None:
                alternatives[fraction] = policy
    oracle = DeadlineController(controller(np.vstack((oracle_a.T, oracle_b, np.zeros_like(oracle_b))), family,
                                            oracle_cost, oracle_effort, commands, actions, interface))
    losses = sum(row[2] < interface.fixed_retreat for row in observations) + sum(group[2] for group in measurements)
    return incumbent, alternatives, oracle, interface.fixed_retreat, error, rewarded, losses


def case(family, law, draw):
    make = WORLDS[family]
    seed = f"feedback-cost-switch:{family}:{draw}"
    incumbent, alternatives, oracle, floor, calibration_error, rewarded, training_losses = build(make, family, law, seed)
    native_value, _, _ = payouts(make, family, law, seed, oracle)
    value, approved, paid = payouts(make, family, law, seed, incumbent)
    released = value if approved else floor

    def switch(fraction):
        if fraction not in alternatives:
            return released, released, False, False, 0, 0, 0
        chosen = alternatives[fraction]
        candidate_value, absolute, inspected_losses = payouts(make, family, law, seed, chosen)
        relative, episodes, differences, additional_losses = absolute and not approved, 0, 0, 0
        if absolute and approved:
            trial = fixed_plant(make, family, law, seed, f"relative:{fraction}")
            try:
                contrast = compare(CheckedTrials(trial), incumbent, chosen, AUDIT, f"assign:{seed}:{fraction}",
                                   stop_on_disagreement=True)
                if trial.blocked:
                    raise ValueError("the feedback switch left its protected command catalogue")
                relative = contrast.disagreement_time is not None
                episodes, differences, additional_losses = contrast.episodes, contrast.disagreements, contrast.paid_losses
            finally:
                trial.close()
        return (candidate_value if absolute else released, candidate_value if relative else released,
                absolute, relative, episodes, differences, inspected_losses + additional_losses)

    fraction = None
    if alternatives:
        screen = fixed_plant(make, family, law, seed, "independent-screen")
        try:
            fraction, _ = select(CheckedTrials(screen), alternatives, SCREEN)
            if screen.blocked:
                raise ValueError("the cost interpolation screen left its protected command catalogue")
        finally:
            screen.close()
    full = switch(1.)
    staged = full if fraction == 1. else switch(fraction)
    rows = ((released, False, None, 0, 0), (full[0], full[2], 1., 0, 0), (full[1], full[3], 1., full[4], full[5]),
            (staged[1], staged[3], fraction, staged[4], staged[5]))
    losses = training_losses + paid + full[-1] + (staged[-1] if fraction != 1. else 0)
    for arm, (score, switched, chosen, trials, differences) in zip(ARMS, rows, strict=True):
        yield dict(family=family, regime=law, draw=draw, arm=arm, offered=bool(alternatives), available=len(alternatives),
                   proposal_fraction=chosen, prototype_released=released, released=score, native=native_value,
                   switched=switched, payoff_loss=score < released - 1e-12, paid_losses=losses, controlled_returns=rewarded,
                   cost_validation_error=calibration_error, relative_trials=trials, relative_disagreements=differences,
                   fit_interactions=FIT, cost_probe_interactions=RETURN_PROBES, screen_cap=SCREEN, relative_cap=AUDIT)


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
