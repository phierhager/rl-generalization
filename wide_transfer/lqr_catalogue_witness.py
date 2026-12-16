"""Bracket the best achievable gain with the native LQR command catalogue."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.checked_command_native_lqr import (
    LQR_CONTROLS, LQR_COST, LQR_EDITED_COST, LQR_GAIN, LqrWitness, quadratic_oracle,
)
from wide_transfer.checked_command_panel import NativeEpisodes
from wide_transfer.panel import REGIMES


DRAWS = range(1054500, 1054564)
ITERATIONS = 256
INTEGER_SWEEPS = 12


def quadratic_form(a, b, penalty, initial, horizon):
    """Return the state-cost quadratic relative to leaving the control at zero."""
    weights = np.sqrt(np.diag(penalty))
    offsets = np.empty((horizon, len(b)))
    responses = np.zeros((horizon, len(b), horizon))
    state, impulse = initial, b
    for step in range(horizon):
        state = a @ state
        offsets[step] = weights * state
        earlier_commands = np.arange(horizon - step)
        responses[step + earlier_commands, :, earlier_commands] = weights * impulse
        impulse = a @ impulse
    response = responses.reshape(-1, horizon)
    return offsets.ravel() @ offsets.ravel(), response.T @ response, 2 * (response.T @ offsets.ravel())


def relax(curvature, linear, effort, levels, iterations=ITERATIONS):
    """Tangent bound with the convex envelope of effort on the discrete catalogue."""
    smoothness = max(2 * np.linalg.norm(curvature, ord=2), np.finfo(float).eps)
    slopes = effort * (levels[1:] + levels[:-1])
    intercepts = effort * levels[:-1] ** 2 - slopes * levels[:-1]
    catalogue_effort = effort * levels**2
    x = y = np.zeros(len(linear))
    momentum, bound, best = 1.0, -np.inf, 0.0
    proposed = x
    rows = np.arange(len(linear))
    for _ in range(iterations):
        step = y - (2 * curvature @ y + linear) / smoothness
        coordinates = np.clip(step[:, None] - slopes / smoothness, levels[:-1], levels[1:])
        costs = .5 * smoothness * (coordinates - step[:, None]) ** 2 + slopes * coordinates + intercepts
        bins = np.argmin(costs, axis=1)
        updated = coordinates[rows, bins]
        state_cost = updated @ (curvature @ updated + linear)
        gradient = 2 * curvature @ updated + linear
        tangent = state_cost - gradient @ updated + np.min(
            gradient[:, None] * levels + catalogue_effort, axis=1).sum()
        magnitude = 1 + abs(state_cost) + np.sum(abs(gradient) * abs(updated))
        magnitude += np.sum(np.max(abs(gradient[:, None] * levels) + catalogue_effort, axis=1))
        bound = max(bound, tangent - 128 * np.finfo(float).eps * magnitude)
        relaxed_cost = state_cost + np.sum(slopes[bins] * updated + intercepts[bins])
        if relaxed_cost < best:
            proposed, best = updated, relaxed_cost
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        y = updated + ((momentum - 1) / next_momentum) * (updated - x)
        x, momentum = updated, next_momentum
    rounded = levels[np.argmin(abs(proposed[:, None] - levels), axis=1)]
    return bound, rounded


def improve(curvature, linear, effort, levels, controls):
    """Find a feasible controller by repeated exact one-command minimization."""
    u = controls.copy()
    quadratic = curvature + effort * np.eye(len(u))
    gradient = 2 * quadratic @ u + linear
    for _ in range(INTEGER_SWEEPS):
        changed = False
        for i in range(len(u)):
            moves = levels - u[i]
            costs = moves * (gradient[i] + quadratic[i, i] * moves)
            change = moves[np.argmin(costs)]
            if np.min(costs) < -1e-12:
                u[i] += change
                gradient += 2 * change * quadratic[:, i]
                changed = True
        if not changed:
            break
    return u @ (quadratic @ u + linear), u


def world(mode, draw):
    return NativeEpisodes("procedural_lqr", mode, 0, f"lqr-catalogue:{draw}")


def trial(mode, draw):
    environment = world(mode, draw)
    try:
        environment.task.reset(mode, True)
        task = environment.task
        initial, a, penalty = task.initial, task.a, task.penalty
        scale = LQR_GAIN if mode == "dynamics" else 1.0
        effort = LQR_EDITED_COST if mode == "objective" else LQR_COST
        steps = task.horizon - 1
        uncontrolled, curvature, linear = quadratic_form(a, task.b * scale, penalty, initial, steps)
        optimum, gains = quadratic_oracle(a, task.b, penalty, ((scale, effort),) * steps)
        available = uncontrolled - initial @ optimum @ initial
        effort *= .5 * scale**2
        lower_cost, rounded = relax(curvature, linear, effort, LQR_CONTROLS)
        at = initial.copy()
        riccati = []
        for factor, cross in gains:
            command = LQR_CONTROLS[np.argmin(LQR_CONTROLS * (factor * LQR_CONTROLS + 2 * (cross @ at)))]
            riccati.append(command)
            at = a @ at + task.b * scale * command
        riccati = np.asarray(riccati)
        riccati_cost = riccati @ (curvature @ riccati + linear) + effort * (riccati @ riccati)
        feasible_cost, feasible = min(
            (improve(curvature, linear, effort, LQR_CONTROLS, u) for u in (rounded, riccati, np.zeros(steps))),
            key=lambda solution: solution[0],
        )
        if not -available - 1e-7 <= feasible_cost <= min(0.0, riccati_cost) + 1e-7 or lower_cost > feasible_cost + 1e-7:
            raise ValueError("inconsistent continuous, discrete, and feasible costs")

        def pay(change):
            gain = np.clip(-change / available, 0, 1) if available > 1e-9 else 0.0
            return task.floor + (1 - task.floor) * float(gain)

        witness = LqrWitness(task, mode)
        for intended in riccati:
            encoded = witness.action()
            if encoded != (int(intended) + 8 - (3 if mode == "actions" else 0)) % len(LQR_CONTROLS):
                raise ValueError("the reference witness differs from the registered rounded Riccati policy")
            _, payout, done = task.step(encoded, mode, True)
        if not done or abs(payout - pay(riccati_cost)) > 1e-8:
            raise ValueError("the cost bracket did not reproduce the native reference trajectory")
    finally:
        environment.close()

    environment = world(mode, draw)
    try:
        environment.task.reset(mode, True)
        if not np.array_equal(environment.task.initial, initial):
            raise ValueError("the paired native controller changed the initial state")
        shift = 3 if mode == "actions" else 0
        for command in feasible:
            encoded = (int(command) + 8 - shift) % len(LQR_CONTROLS)
            _, achieved, done = environment.task.step(encoded, mode, True)
        if not done or abs(achieved - pay(feasible_cost)) > 1e-8:
            raise ValueError("the feasible sequence did not reproduce its native payout")
        # Both the tangent lower bound and the original continuous optimum bound the discrete cost.
        upper = max(achieved, pay(max(lower_cost, -available)))
        return dict(regime=mode, draw=draw, riccati=payout, feasible=achieved, catalogue_upper=upper,
                    width=upper - achieved, available=available, uncontrolled=uncontrolled)
    finally:
        environment.close()


def study(mode, output):
    rows = [trial(mode, draw) for draw in DRAWS]
    floor = .25
    tail = .05 / (2 * len(REGIMES))
    feasible = [(row["feasible"] - floor) / (1 - floor) for row in rows]
    remaining = [(1 - row["catalogue_upper"]) / (1 - floor) for row in rows]
    fields = ("riccati", "feasible", "catalogue_upper", "width")
    cell = dict(regime=mode, draws=len(rows), **{field: mean(row[field] for row in rows) for field in fields},
                feasible_lower=floor + (1 - floor) * lower_mean(feasible, tail),
                catalogue_population_upper=1 - (1 - floor) * lower_mean(remaining, tail))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "lqr-catalogue.csv", [cell])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.output)
