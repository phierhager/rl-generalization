"""Test which measured transition directions support a fitted feedback decision."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_control_prior_development import MeasuredController, WORLDS, fixed_plant, physical_state, prior
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.program_bank_development import checked
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_adaptive_structure import verify


ARMS = ("reset_only", "uniform_pulses", "feedback_directions")
REGIMES = ("stationary", "dynamics")
DRAWS = range(1063700, 1063712)
ENGINEERING, SHARDS, RESETS = 1063760, 4, 32
COMMON, VALIDATE = 768, 768
PROBE_BUDGETS = (12, 48, 1024)
CALIBRATION_FACTOR = 2.


def feedback_basis(gain):
    size = len(gain)
    return np.vstack((np.eye(size), -gain, np.zeros(size)))


def response_uncertainty(design, target):
    """Return the attainable width per unit of measured root mean squared residual."""
    _, values, vectors = np.linalg.svd(design / np.sqrt(len(design)), full_matrices=False)
    if vectors.shape[0] < design.shape[1]:
        raise ValueError("the probe cohort needs at least as many rows as regressors")
    observed = values > 1e-8 * values[0]
    projected = vectors @ target
    null = float(np.linalg.norm(projected[~observed]))
    if null > 1e-8 * np.linalg.norm(target):
        return null, None
    width = np.linalg.norm(projected[observed] / values[observed, None], ord=2)
    return null, float(width)


class DirectionalPulse:
    """Choose a command by the reduction in uncertainty about the fitted feedback map."""

    def __init__(self, design, fitted, gain, commands):
        self.inverse = np.linalg.inv(design.T @ design + .25 * np.eye(design.shape[1]))
        self.fitted, self.target = fitted, feedback_basis(gain)
        self.commands = np.asarray(commands, dtype=float)

    def regressors(self, states):
        return np.column_stack((states, self.commands, np.ones(len(self.commands))))

    def benefit(self, vectors, inverse):
        weights = vectors @ inverse
        return np.sum(np.square(weights @ self.target), axis=1) / (1. + np.sum(weights * vectors, axis=1))

    def choose(self, state, lookahead):
        choices = self.regressors(np.tile(state, (len(self.commands), 1)))
        estimate = self.benefit(choices, self.inverse)
        if lookahead:
            successors = choices @ self.fitted
            for i, (vector, after) in enumerate(zip(choices, successors, strict=True)):
                direction = self.inverse @ vector
                updated = self.inverse - np.outer(direction, direction) / (1. + vector @ direction)
                next_design = self.regressors(np.tile(after, (len(self.commands), 1)))
                estimate[i] += self.benefit(next_design, updated).max()
        return int(estimate.argmax())

    def observe(self, measurement):
        direction = self.inverse @ measurement
        self.inverse -= np.outer(direction, direction) / (1. + measurement @ direction)


def collect(environment, family, actions, commands, budget, depth, seed, directed=None):
    ledger = PayoffObserver(environment)
    world = CheckedTrials(environment)
    rng = Random(seed)
    reference = Controller(Representation(), world.interface.fallback)
    measured, outcomes = [], []
    while world.spent + depth + 2 <= budget:
        observation = world.reset()
        for remaining in range(depth, 0, -1):
            state = physical_state(family, observation.public)
            index = rng.randrange(len(actions)) if directed is None else directed.choose(state, remaining > 1)
            _, outcome = world.step(actions[index])
            observation = outcome.observation
            measurement = np.r_[state, commands[index], 1.]
            measured.append(measurement)
            outcomes.append(physical_state(family, observation.public))
            if directed is not None:
                directed.observe(measurement)
            if outcome.done:
                break
        if not outcome.done:
            world.step(reference.fallback)
    while world.spent < budget:
        episode(world, budget, reference)
    if world.spent != budget or environment.blocked or not measured:
        raise ValueError("the protected direction probes exceeded the charged design")
    return np.asarray(measured), np.asarray(outcomes), sum(p.reward < ledger.floor for p in ledger.paid)


def linear_fit(design, outcomes):
    return np.linalg.lstsq(design, outcomes, rcond=1e-8)[0]


def controller(fitted, family, cost, effort, commands, actions, interface):
    return MeasuredController(family, (fitted[:-2].T, fitted[-2], fitted[-1]), cost, effort, commands, actions,
                              interface.fallback, interface.horizon)


def certify_prediction(design, fitted, native, model, held):
    nx = len(model.linear_gain)
    basis = feedback_basis(model.linear_gain)
    predicted, actual = fitted.T @ basis, native.T @ basis
    measured_error = np.sqrt(np.mean(np.square(held[0] @ fitted - held[1]).sum(axis=1)))
    native_error = np.sqrt(np.mean(np.square(design @ (native - fitted)).sum(axis=1)))
    radius = max(abs(np.linalg.eigvals(predicted)))
    actual_radius = max(abs(np.linalg.eigvals(actual)))
    null, width = response_uncertainty(design, basis)
    metrics = dict(rank=int(np.linalg.matrix_rank(design)), null_projection=null, width=width, predicted_radius=float(radius),
                   native_radius=float(actual_radius), held_rms=float(measured_error), native_rms=float(native_error),
                   local_linearization_inside=bool(native_error <= CALIBRATION_FACTOR * measured_error),
                   distortion=None, measured_error_bound=None, checked_stable=False)
    if radius < 1. - 1e-8:
        metric = solve_discrete_lyapunov(predicted.T, np.eye(nx))
        root = np.linalg.cholesky((metric + metric.T) / 2).T
        scale = np.linalg.solve(root, np.eye(nx))
        _, leverage = response_uncertainty(design, basis @ scale)
        distortion = np.linalg.norm(root @ (actual - predicted) @ scale, ord=2)
        bound = None if leverage is None else CALIBRATION_FACTOR * measured_error * np.linalg.norm(root, ord=2) * leverage
        contraction = np.linalg.norm(root @ predicted @ scale, ord=2)
        metrics.update(distortion=float(distortion), measured_error_bound=float(bound) if bound is not None else None,
                       checked_stable=bool(bound is not None and contraction + bound < 1.))
    return metrics


def payouts(make, family, law, seed, policy):
    audit = fixed_plant(make, family, law, seed, "audit")
    assessment = fixed_plant(make, family, law, seed, "assessment")
    try:
        approved = checked(audit, policy)
        ledger = PayoffObserver(assessment)
        world = CheckedTrials(assessment)
        cap = world.interface.horizon + 1
        rewards = [episode(world, world.spent + cap, policy).returned for _ in range(RESETS)]
        if audit.blocked or assessment.blocked:
            raise ValueError("the fitted feedback exceeded the protected catalogue")
        return mean(rewards), approved, sum(p.reward < ledger.floor for p in ledger.paid)
    finally:
        audit.close()
        assessment.close()


def case(family, law, draw, budgets):
    make = WORLDS[family]
    seed = f"closed-loop-directions:{family}:{draw}"
    source = fixed_plant(make, family, law, seed, "common")
    try:
        interface = source.interface
        actions = tuple(command for command in interface.protected if command != interface.fallback)
        matrix, effect, cost, effort, commands = prior(family, law, source.task)
        native = np.vstack((matrix.T, effect, np.zeros_like(effect)))
        design, responses, initial_losses = collect(source, family, actions, commands, COMMON, 1, seed)
    finally:
        source.close()
    initial = linear_fit(design, responses)
    base = controller(initial, family, cost, effort, commands, actions, interface)
    witness = DeadlineController(controller(native, family, cost, effort, commands, actions, interface))
    witness_return, _, _ = payouts(make, family, law, seed, witness)
    validation = fixed_plant(make, family, law, seed, "validation")
    try:
        hold_x, hold_y, validation_losses = collect(validation, family, actions, commands, VALIDATE, 3, f"held:{seed}")
    finally:
        validation.close()
    floor = interface.fixed_retreat
    for budget, arm in product(budgets, ARMS):
        source = fixed_plant(make, family, law, seed, "probes")
        try:
            depth = 1 if arm == "reset_only" else 3
            directed = DirectionalPulse(design, initial, base.linear_gain, commands) if arm == "feedback_directions" else None
            extra_x, extra_y, probe_losses = collect(source, family, actions, commands, budget, depth, f"probes:{seed}", directed)
        finally:
            source.close()
        x, y = np.vstack((design, extra_x)), np.vstack((responses, extra_y))
        fitted = linear_fit(x, y)
        model = controller(fitted, family, cost, effort, commands, actions, interface)
        value, approved, assessed_losses = payouts(make, family, law, seed, DeadlineController(model))
        yield dict(family=family, regime=law, draw=draw, arm=arm, probe_budget=budget, probe_transitions=len(extra_x),
                   fit_interactions=COMMON + budget, validation_interactions=VALIDATE, value=value,
                   witness=witness_return, approved=approved, released=value if approved else floor,
                   paid_losses=initial_losses + validation_losses + probe_losses + assessed_losses,
                   **certify_prediction(x, fitted, native, model, (hold_x, hold_y)))


def study(family, shard, output, smoke):
    verify()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = REGIMES[:1] if smoke else REGIMES
    budgets = PROBE_BUDGETS[-1:] if smoke else PROBE_BUDGETS
    rows = [row for draw, law in product(draws, modes) for row in case(family, law, draw, budgets)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
