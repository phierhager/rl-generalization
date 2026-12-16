"""Check whether protected terminal returns identify a useful feedback cost."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import least_squares

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.checked_command_native_lqr import LQR_CONTROLS
from wide_transfer.closed_loop_directions_development import (collect, controller, feedback_basis, linear_fit, payouts,
                                                              response_uncertainty)
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_control_prior_development import WORLDS, fixed_plant, physical_state, prior
from wide_transfer.relative_feedback_double_pendulum import COMMANDS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_adaptive_structure import verify


REGIMES = ("stationary", "dynamics")
ARMS = ("prototype_bank", "learned_cost", "native_cost")
DRAWS = range(1064500, 1064512)
ENGINEERING, SHARDS = 1064560, 4
FIT, RETURN_PROBES = 1536, 8192
EFFORTS = (.025, .25, 2.5)
CONTROL = {"procedural_lqr": LQR_CONTROLS, "double_pendulum": COMMANDS}


def response_data(make, family, law, seed, actions, commands):
    groups = []
    for depth in (1, 3):
        source = fixed_plant(make, family, law, seed, f"identify:{depth}")
        try:
            groups.append(collect(source, family, actions, commands, FIT // 2, depth, f"identify:{depth}:{seed}"))
        finally:
            source.close()
    return groups


def estimate_cost(start, path_costs, payout):
    if len(payout) < 12 or (payout > 1e-6).sum() < 4:
        return None
    width = path_costs.shape[1]
    n_context = start.shape[1]

    def model(coefficients):
        return start @ coefficients[:n_context] - path_costs @ coefficients[n_context:]

    def residual(coefficients):
        error = np.clip(model(coefficients), 0., 1.) - payout
        return np.r_[error, .025 * coefficients]

    lower = np.r_[np.full(n_context, -np.inf), np.zeros(width)]
    initial = np.r_[payout.mean(), np.zeros(n_context - 1), np.full(width, .002)]
    result = least_squares(residual, initial, bounds=(lower, np.inf), max_nfev=100)
    return result.x if np.isfinite(result.x).all() and result.x[n_context:-2].sum() > 1e-7 else None


def target_model(rows, floor):
    starts = np.stack([row[0] for row in rows])
    costs = np.stack([row[1] for row in rows])
    gain = (np.asarray([row[2] for row in rows]) - floor) / (1 - floor)
    policy = np.asarray([row[3] for row in rows])
    scale = np.maximum(np.quantile(np.sqrt(costs), .9, axis=0), .01)
    local = np.maximum(np.sum(np.square(starts), axis=1), .25)
    design = np.c_[np.ones(len(starts)), np.square(starts) / local[:, None]]
    normalized = costs / np.square(scale) / local[:, None]
    checks = []
    for held in (policy % 2 == 0, policy % 2 == 1):
        fitted = estimate_cost(design[~held], normalized[~held], gain[~held])
        if fitted is None:
            return None, None, int((gain > 1e-6).sum())
        forecast = np.clip(design[held] @ fitted[:design.shape[1]] - normalized[held] @ fitted[design.shape[1]:], 0., 1.)
        reference = float(np.square(gain[held] - gain[~held].mean()).mean())
        checks.append(float(np.square(gain[held] - forecast).mean()) / max(reference, 1e-12))
    fitted = estimate_cost(design, normalized, gain)
    weights = fitted[design.shape[1]:] / np.square(scale) if fitted is not None and max(checks) < 1. else None
    return weights, max(checks), int((gain > 1e-6).sum())


def collect_returns(make, family, law, seed, bank, action_values):
    source = fixed_plant(make, family, law, seed, "cost-evidence")
    try:
        world = CheckedTrials(source)
        interface = world.interface
        cap = interface.horizon + 1
        reps = RETURN_PROBES // (len(bank) * cap)
        rows = []
        for _ in range(reps):
            for index, candidate in enumerate(bank):
                trial = episode(world, RETURN_PROBES, candidate)
                start = physical_state(family, trial.observation.public)
                moves = [(action, result) for _, action, result in trial.trace if action in action_values]
                observed = np.asarray([physical_state(family, result.observation.public) for _, result in moves]).reshape(-1, len(start))
                control = np.asarray([action_values[action] for action, _ in moves])
                missing = 1 - len(moves) / (interface.horizon - 1)
                costs = np.r_[np.square(observed).sum(axis=0) / (interface.horizon - 1),
                              np.square(control).sum() / (interface.horizon - 1), missing]
                rows.append((start, costs, trial.returned, index))
        reference = Controller(Representation(), interface.fallback)
        while world.spent < RETURN_PROBES:
            episode(world, RETURN_PROBES, reference)
        if source.blocked or world.spent != RETURN_PROBES:
            raise ValueError("cost discovery violated the registered protected evidence budget")
        return rows
    finally:
        source.close()


def case(family, law, draw):
    make = WORLDS[family]
    seed = f"feedback-cost-identification:{family}:{draw}"
    source = fixed_plant(make, family, law, seed, "plant")
    try:
        interface = source.interface
        actions = tuple(key for key in interface.protected if key != interface.fallback)
        commands = CONTROL[family]
        oracle_a, oracle_b, oracle_cost, oracle_effort, _ = prior(family, law, source.task)
    finally:
        source.close()
    measurements = response_data(make, family, law, seed, actions, commands)
    latest = measurements[-1][1]
    reset_variation = np.var(measurements[0][0][:, :-2], axis=0)
    scaled = 1. / np.maximum(np.var(latest, axis=0), .025)
    scaled /= scaled.mean()
    resetting = scaled * (.1 + reset_variation / max(reset_variation.max(), .025))
    resetting /= resetting.mean()
    for x, y, _ in measurements:
        fitted = linear_fit(x, y)
        typical = controller(fitted, family, np.diag(scaled), .25, commands, actions, interface)
        if response_uncertainty(x, feedback_basis(typical.linear_gain))[1] is not None:
            break
    bank = [DeadlineController(controller(fitted, family, np.diag(cost), effort, commands, actions, interface))
            for cost, effort in product((scaled, resetting), EFFORTS)]
    rows = collect_returns(make, family, law, seed, bank, dict(zip(actions, commands, strict=True)))
    mean_returns = [mean(row[2] for row in rows if row[3] == index) for index in range(len(bank))]
    selected = bank[int(np.argmax(mean_returns))]
    weights, error, rewarded = target_model(rows, interface.fixed_retreat)
    learned = selected
    offered = False
    if weights is not None:
        objective = np.diag(weights[:-2] + 1e-7)
        proposal = controller(fitted, family, objective, max(1e-7, weights[-2]), commands, actions, interface)
        if response_uncertainty(x, feedback_basis(proposal.linear_gain))[1] is not None:
            learned, offered = DeadlineController(proposal), True
    oracle = DeadlineController(controller(np.vstack((oracle_a.T, oracle_b, np.zeros_like(oracle_b))), family,
                                            oracle_cost, oracle_effort, commands, actions, interface))
    for arm, candidate in zip(ARMS, (selected, learned, oracle), strict=True):
        value, approval, losses = payouts(make, family, law, seed, candidate)
        yield dict(family=family, regime=law, draw=draw, arm=arm, rewarded=rewarded, trials=len(rows),
                   learned_objective=weights is not None, offered=offered, validation_error_ratio=error, approved=approval, value=value,
                   released=value if approval else interface.fixed_retreat, assessment_paid_losses=losses,
                   below_retreat_probes=sum(row[2] < interface.fixed_retreat for row in rows),
                   fit_paid_losses=sum(group[2] for group in measurements), fit_interactions=FIT,
                   return_probe_interactions=RETURN_PROBES)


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
