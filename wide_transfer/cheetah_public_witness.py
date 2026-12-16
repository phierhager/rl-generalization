"""Test how much a simulator-known Cheetah planner can infer from a public pose history."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.archived_panel import ArchiveEpisodes
from wide_transfer.archived_study import lock
from wide_transfer.archived_witness import cheetah_plan
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "cheetah"
REGIMES = ("stationary", "observation", "dynamics")
ARMS = ("native_state", "propagated_reset", "current_pose", "pose_history")
DRAWS = range(972400, 972464)
SHARDS = 4
PREFIX = 8


def approximate(task, first, prior, last, prefix, arm):
    import mujoco

    native = task.env.physics
    model = native.model.ptr
    if (model.nq != model.nv or int(model.joint("rootx").qposadr[0]) != 0
            or int(model.joint("rootx").dofadr[0]) != 0):
        raise ValueError("the registered Cheetah readout omits exactly the horizontal position")
    data = mujoco.MjData(model)
    size = model.nq - 1
    data.qpos[0] = 0
    data.qpos[1:] = first.public[:size]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    interval = round(task.env.control_timestep() / native.timestep())
    for command in prefix:
        data.ctrl[:] = task.controls[command]
        mujoco.mj_step(model, data, nstep=interval)
    if arm in ("current_pose", "pose_history"):
        data.qpos[1:] = last.public[:size]
        if arm == "current_pose":
            data.qvel[:] = 0
        else:
            data.qvel[1:] = (last.public[:size] - prior.public[:size]) / task.env.control_timestep()
        mujoco.mj_forward(model, data)

    # Supply the same planner with either its native state or an independently constructed state.
    physics = SimpleNamespace(model=native.model, data=SimpleNamespace(ptr=data), timestep=native.timestep)
    environment = SimpleNamespace(physics=physics, control_timestep=task.env.control_timestep)
    proxy = SimpleNamespace(env=environment, ground=task.ground, friction=task.friction,
                            controls=task.controls, feedback=task.feedback, origin=0.0, distance=task.distance)
    return SimpleNamespace(task=proxy), data


def case(mode, draw, arm):
    seed = f"public-cheetah-progress:{draw}"
    source = expose_public(ArchiveEpisodes(FAMILY, mode, 0, f"evaluation:{seed}"))
    try:
        world = CheckedTrials(source)
        task = source.task
        initial = current = world.reset()
        order = Random(f"warm-prefix:{seed}")
        options = tuple(sorted(set(action for pair in task.feedback for action in pair)))
        prefix = tuple(action for command in order.choices(options, k=4) for action in (command, command))
        if len(prefix) != PREFIX:
            raise ValueError("the warm command plan did not match the shared prefix")
        for command in prefix:
            prior = current
            _, result = world.step(command)
            current = result.observation
            if result.done:
                return dict(family=FAMILY, regime=mode, draw=draw, arm=arm, value=result.reward, steps=world.spent,
                            planned=False, horizontal_error=None, velocity_error=None)

        velocity_error, horizontal_error = 0.0, 0.0
        planner_world = source
        if arm != "native_state":
            planner_world, estimate = approximate(task, initial, prior, current, prefix, arm)
            actual = task.env.physics.data
            velocity_error = float(np.abs(estimate.qvel - actual.qvel).mean())
            horizontal_error = abs(float(estimate.qpos[0]) - (float(actual.qpos[0]) - task.origin))
        commands = cheetah_plan(planner_world, mode, f"plan:{seed}", world.interface.horizon - world.spent, ())
        for command in commands:
            _, result = world.step(int(command))
            if result.done:
                break
        else:
            _, result = world.step(world.interface.fallback)
        if source.blocked or world.spent > world.interface.horizon + 1:
            raise ValueError("the public planner exceeded the registered interface")
        return dict(family=FAMILY, regime=mode, draw=draw, arm=arm, value=result.reward, steps=world.spent,
                    planned=True, horizontal_error=horizontal_error, velocity_error=velocity_error)
    finally:
        source.close()


def study(mode, shard, output):
    lock()
    rows = [case(mode, draw, arm) for draw in DRAWS[shard::SHARDS] for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        errors = {field: [row[field] for row in group if row[field] is not None]
                  for field in ("horizontal_error", "velocity_error")}
        cells.append(dict(family=FAMILY, regime=mode, arm=arm, draws=len(group), success=sum(row["value"] == 1 for row in group),
                          planned=sum(row["planned"] for row in group), value=mean(row["value"] for row in group),
                          steps=mean(row["steps"] for row in group),
                          **{field: mean(values) if values else None for field, values in errors.items()}))
    write_csv(output / "cheetah-public-witness.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.shard, args.output)
