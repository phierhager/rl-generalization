"""Compare feasible Hopper controls using the registered command catalogue."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from confirmatory.study import write_csv
from wide_transfer.archived_witness import gaits, pulses
from wide_transfer.panel import REGIMES
from wide_transfer.partial_repair_panel import (HOPPER_GAIN, HOP_ALT_HOLD, HOP_ALT_REWARD, HOP_HOLD, HOP_REWARD,
                                                PartialRepairEpisodes)
from wide_transfer.partial_repair_study import lock
from wide_transfer.partial_repair_witness import HopperWitness
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "hopper"
DRAWS = range(1052500, 1052516)
SHARDS = 4
ARMS = ("registered_short_search", "full_trajectory_search")
ROUNDS = 12


class HopperRollouts:
    def __init__(self, task, mode):
        import mujoco

        physics = task.env.physics
        self.model = model = physics.model.ptr
        self.scratch = mujoco.MjData(model)
        self.interval = round(task.env.control_timestep() / physics.timestep())
        self.actions = np.asarray(task.actions)
        if mode == "actions":
            self.actions = -self.actions[:, ::-1]
        model.actuator_gear[:] = (HOPPER_GAIN if mode == "dynamics" else 1.0) * task.gear
        self.speed_target = 2 * (HOP_ALT_REWARD if mode == "objective" else HOP_REWARD)
        self.hold = HOP_ALT_HOLD if mode == "objective" else HOP_HOLD
        self.bodies = tuple(int(model.body(name).id) for name in ("torso", "pelvis", "thigh", "calf", "foot"))
        self.torso_pose = int(model.joint("rooty").qposadr.item())
        self.torso_velocity = int(model.joint("rooty").dofadr.item())
        self.forward_joint = int(model.joint("rootx").dofadr.item())
        state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.initial = np.empty(mujoco.mj_stateSize(model, state))
        mujoco.mj_getState(model, physics.data.ptr, self.initial, state)
        self.warmstart = physics.data.qacc_warmstart.copy()
        self.first_states = self.first_warmstarts = None
        height, speed = self.geometry(self.initial)
        if not (np.isclose(height, physics.height(), atol=1e-10) and np.isclose(speed, physics.speed(), atol=1e-10)):
            raise ValueError("the batched kinematics disagreed with the native Hopper reset")
        if mode == "dynamics" and physics.legacy_step and model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4:
            # The first native Euler substep uses the actuator moment cached at reset.
            self.first_states = np.empty((len(self.actions), self.initial.size))
            self.first_warmstarts = np.empty((len(self.actions), model.nv))
            for command, torque in enumerate(self.actions):
                mujoco.mj_copyData(self.scratch, model, physics.data.ptr)
                self.scratch.ctrl[:] = torque
                mujoco.mj_step2(model, self.scratch)
                if self.interval > 1:
                    mujoco.mj_step(model, self.scratch, nstep=self.interval - 1)
                mujoco.mj_getState(model, self.scratch, self.first_states[command], state)
                self.first_warmstarts[command] = self.scratch.qacc_warmstart

    @staticmethod
    def vertical(vector, angle):
        return np.cos(angle) * vector[2] - np.sin(angle) * vector[0]

    def geometry(self, states):
        model = self.model
        pose = states[..., 1:1 + model.nq] - model.qpos0
        velocity = states[..., 1 + model.nq:1 + model.nq + model.nv]
        angle = pose[..., self.torso_pose]
        rotation = velocity[..., self.torso_velocity]
        forward, height = velocity[..., self.forward_joint], np.zeros_like(angle)
        total_speed = np.zeros_like(angle)
        total_mass = 0.0
        heights = []
        for index, body in enumerate(self.bodies):
            if index:
                offset = self.vertical(model.body_pos[body], angle)
                height = height + offset
                forward = forward + rotation * offset
                joint = model.body_jntadr[body]
                angle = angle + pose[..., model.jnt_qposadr[joint]]
                rotation = rotation + velocity[..., model.jnt_dofadr[joint]]
            offset = self.vertical(model.body_ipos[body], angle)
            mass = model.body_mass[body]
            heights.append(height + offset)
            total_speed += mass * (forward + rotation * offset)
            total_mass += mass
        return heights[0] - heights[-1], total_speed / total_mass

    def trajectory(self, simulator, programs):
        initial, warmstart = self.initial, self.warmstart
        prefix = self.first_states is not None
        if prefix:
            initial = self.first_states[programs[:, 0]]
            warmstart = self.first_warmstarts[programs[:, 0]]
            programs = programs[:, 1:]
        controls = np.repeat(self.actions[programs], self.interval, axis=1)
        states, _ = simulator.rollout(self.model, self.scratch, initial, controls, initial_warmstart=warmstart)
        sampled = states[:, self.interval - 1::self.interval]
        return np.concatenate((initial[:, None, :], sampled), axis=1) if prefix else sampled

    def score(self, simulator, programs):
        height, speed = self.geometry(self.trajectory(simulator, programs))
        standing = np.minimum(height - .6, 2.0 - height) / .6
        moving = (speed - self.speed_target) / self.speed_target
        headroom = np.minimum(standing, moving)
        windows = sliding_window_view(headroom, self.hold, axis=1)
        successful = windows.min(axis=-1) >= 0
        last = programs.shape[1]
        arrival = np.where(successful.any(axis=1), successful.argmax(axis=1) + self.hold - 1, last)
        shaped = (windows.min(axis=-1) + .20 * windows.mean(axis=-1)).max(axis=1)
        return shaped, arrival


def plan(task, mode, horizon, seed):
    from mujoco import rollout

    model = HopperRollouts(task, mode)
    rng = np.random.default_rng(seed)
    effects = np.asarray(task.feedback)
    commands = np.arange(len(task.actions))
    constants = np.repeat(commands[:, None], horizon, axis=1)
    batch = np.vstack((constants, gaits(64, horizon, effects, rng), pulses(64, horizon, commands, rng)))
    total = 0
    with rollout.Rollout() as simulator:
        for _ in range(ROUNDS):
            score, arrival = model.score(simulator, batch)
            total += len(batch)
            ranking = np.lexsort((-score, arrival))
            top = ranking[0]
            if arrival[top] < horizon:
                return batch[top], int(arrival[top]) + 1, total
            elite = batch[ranking[:12]]
            children = elite[rng.integers(len(elite), size=96)].copy()
            sources = np.vstack((elite[rng.integers(len(elite), size=32)], gaits(32, horizon, effects, rng),
                                 pulses(32, horizon, commands, rng)))
            for child, donor in zip(children, sources, strict=True):
                start = int(rng.integers(horizon))
                stop = min(horizon, start + int(rng.integers(3, 45)))
                child[start:stop] = donor[start:stop]
            batch = np.vstack((elite, children, gaits(16, horizon, effects, rng), pulses(16, horizon, commands, rng)))
    return elite[0], None, total


def case(mode, draw, arm):
    source = f"hopper-feasibility:{draw}"
    seed = Random(f"planning:{source}").getrandbits(32)
    environment = PartialRepairEpisodes(FAMILY, mode, 0, source)
    try:
        world = CheckedTrials(environment)
        world.reset()
        live = world.interface.horizon - 1
        prediction, programs = None, 0
        if arm == "registered_short_search":
            witness = HopperWitness(environment.task, mode, seed)
            schedule = (witness.action() for _ in range(live))
        else:
            schedule, prediction, programs = plan(environment.task, mode, live, seed)
        for command in schedule:
            _, outcome = world.step(int(command))
            if outcome.done:
                break
        else:
            _, outcome = world.step(world.interface.fallback)
        if environment.blocked or world.spent > world.interface.horizon + 1:
            raise ValueError("the Hopper comparison exceeded its registered action interface")
        return dict(family=FAMILY, regime=mode, draw=draw, arm=arm, value=float(outcome.reward), steps=world.spent,
                    forecast_step=prediction, programs=programs, gain=outcome.reward > world.interface.fixed_retreat)
    finally:
        environment.close()


def study(mode, shard, output):
    lock()
    rows = [case(mode, draw, arm) for draw in DRAWS[shard::SHARDS] for arm in ARMS]
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=FAMILY, regime=mode, arm=arm, draws=len(group), success=sum(row["gain"] for row in group),
                          forecasts=sum(row["forecast_step"] is not None for row in group),
                          **{column: mean(row[column] for row in group) for column in ("value", "steps", "programs")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "hopper-feasibility.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.shard, args.output)
