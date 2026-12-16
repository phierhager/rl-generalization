"""Measure how estimated initial-state uncertainty affects Cheetah plan selection."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.archived_panel import ArchiveEpisodes
from wide_transfer.archived_study import lock
from wide_transfer.archived_witness import cheetah_plan
from wide_transfer.cheetah_public_witness import FAMILY, approximate
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


MODE = "observation"
CALIBRATION = range(972480, 972512)
DRAWS = range(972520, 972552)
SHARDS = 4
SCENARIOS = 7
BUDGETS = (1, 6)
ARMS = ("nominal", "robust_rank", "robust_gate")


def start(draw):
    seed = f"cheetah-plan-uncertainty:{draw}"
    environment = expose_public(ArchiveEpisodes(FAMILY, MODE, 0, f"evaluation:{seed}"))
    try:
        world = CheckedTrials(environment)
        task = environment.task
        initial = current = world.reset()
        rng = Random(f"warm-prefix:{seed}")
        choices = tuple(sorted(set(action for pair in task.feedback for action in pair)))
        prefix = tuple(action for selected in rng.choices(choices, k=4) for action in (selected, selected))
        for command in prefix:
            previous = current
            _, result = world.step(command)
            current = result.observation
            if result.done:
                return environment, world, None, result.reward
        inputs = initial, previous, current, prefix
        return environment, world, inputs, None
    except Exception:
        environment.close()
        raise


def full_state(physics):
    import mujoco

    model = physics.model.ptr
    kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
    vector = np.empty(mujoco.mj_stateSize(model, kind))
    mujoco.mj_getState(model, physics.data.ptr, vector, kind)
    return vector


def scenario_errors():
    errors = []
    for draw in CALIBRATION:
        environment, _, inputs, _ = start(draw)
        try:
            if inputs is None:
                continue
            task = environment.task
            estimate, _ = approximate(task, *inputs, "pose_history")
            actual = full_state(task.env.physics)
            actual[1] -= task.origin
            residual = actual - full_state(estimate.task.env.physics)
            residual[0] = 0.0
            errors.append(residual)
        finally:
            environment.close()
    if len(errors) < 2 * SCENARIOS:
        raise ValueError("the independent protected recalibration did not produce enough state errors")
    samples = np.asarray(errors)
    scaling = np.maximum(np.max(np.abs(samples), axis=0), 1e-8)
    normalized = samples / scaling
    distances = np.square(normalized).sum(axis=1)
    selected = []
    for _ in range(SCENARIOS):
        index = int(np.argmax(distances))
        selected.append(index)
        distances = np.minimum(distances, np.square(normalized - normalized[index]).sum(axis=1))
        distances[selected] = -1
    return np.vstack((np.zeros(samples.shape[1]), samples[selected]))


def predictions(estimate, plans, residuals):
    import mujoco
    from mujoco import rollout

    task = estimate.task
    physics = task.env.physics
    model = physics.model.ptr
    scratch = mujoco.MjData(model)
    initial = full_state(physics) + residuals
    interval = round(task.env.control_timestep() / physics.timestep())
    commands = np.asarray(task.controls)[plans]
    commands = np.repeat(commands, interval, axis=1)
    with rollout.Rollout() as runner:
        trajectories, _ = runner.rollout(model, scratch, np.tile(initial, (len(plans), 1)),
                                         np.repeat(commands, len(initial), axis=0))
    furthest = trajectories[:, interval - 1::interval, 1].max(axis=1)
    return np.maximum(furthest.reshape(len(plans), len(residuals)), initial[:, 1])


def execute(draw, actions):
    environment, world, _, payout = start(draw)
    try:
        task = environment.task
        largest = float(task.env.physics.data.qpos[0]) - task.origin
        if payout is not None:
            return payout, largest
        for action in actions:
            _, result = world.step(int(action))
            largest = max(largest, float(task.env.physics.data.qpos[0]) - task.origin)
            if result.done:
                break
        else:
            _, result = world.step(world.interface.fallback)
        if environment.blocked or world.spent > world.interface.horizon + 1:
            raise ValueError("plan evaluation exceeded the registered interface")
        return result.reward, largest
    finally:
        environment.close()


def case(draw, residuals):
    environment, world, inputs, payout = start(draw)
    try:
        task = environment.task
        target = task.distance
        floor = world.interface.fixed_retreat
        if inputs is None:
            plans, forecast = (), None
        else:
            estimate, _ = approximate(task, *inputs, "pose_history")
            limit = world.interface.horizon - world.spent
            plans = np.asarray([cheetah_plan(estimate, MODE, f"uncertain-plan:{draw}:{index}", limit, ())
                                for index in range(max(BUDGETS))])
            forecast = predictions(estimate, plans, residuals)
    finally:
        environment.close()

    realized = [execute(draw, plan) for plan in plans]
    for budget in BUDGETS:
        if forecast is None:
            for arm in ARMS:
                yield dict(draw=draw, budget=budget, arm=arm, released=payout, would_release=False, candidate=None,
                           nominal=None, lower=None, measured=None, gap=None, lower_missed=False, erroneous_optimism=False)
            continue
        points = forecast[:budget, 0]
        minima = forecast[:budget].min(axis=1)
        nominal, cautious = int(points.argmax()), int(minima.argmax())
        for arm, selected in zip(ARMS, (nominal, cautious, cautious), strict=True):
            used = arm != "robust_gate" or bool(minima[selected] >= target)
            payoff, distance = realized[selected]
            measured = min(distance, target)
            yield dict(draw=draw, budget=budget, arm=arm, released=payoff if used else floor, would_release=used, candidate=selected,
                       nominal=float(points[selected]), lower=float(minima[selected]), measured=measured,
                       gap=float(min(points[selected], target) - measured), lower_missed=measured < min(minima[selected], target),
                       erroneous_optimism=used and points[selected] >= target and payoff == floor)


def study(shard, output):
    lock()
    residuals = scenario_errors()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(draw, residuals)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    totals = []
    for budget in BUDGETS:
        for arm in ARMS:
            group = [row for row in rows if (row["budget"], row["arm"]) == (budget, arm)]
            totals.append(dict(budget=budget, arm=arm, draws=len(group), released=mean(r["released"] for r in group),
                               **{field: sum(row[field] for row in group) for field in
                                  ("would_release", "lower_missed", "erroneous_optimism")},
                               **{field: mean(values) if (values := [row[field] for row in group if row[field] is not None]) else None
                                  for field in ("nominal", "lower", "measured", "gap")}))
    write_csv(output / "cheetah-plan-uncertainty.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.shard, args.output)
