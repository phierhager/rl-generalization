"""Test whether longer native-model search improves the Fish Swim feasibility bound."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.archived_witness import gaits, pulses
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.live_response_witness import FishWitness
from wide_transfer.panel import REGIMES
from wide_transfer.stochastic_witness import swim_sequences
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "fish_swim"
DRAWS = range(1042500, 1042516)
SHARDS = 4
ROUNDS = 12
ARMS = ("short_receding", "full_horizon_search")


class FishRollouts:
    def __init__(self, task, regime):
        import mujoco

        self.mujoco = mujoco
        self.physics = task.env.physics
        self.model = model = self.physics.model.ptr
        self.interval = round(task.env.control_timestep() / self.physics.timestep())
        self.state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.scratch = mujoco.MjData(model)
        body = int(model.body("torso").id)
        root = int(model.joint("root").id)
        origin = int(model.jnt_qposadr[root])
        mouth = int(model.geom("mouth").id)
        goal = int(model.geom("target").id)
        if origin != 0 or model.geom_bodyid[mouth] != body or model.geom_bodyid[goal] != 0:
            raise ValueError("the native Fish Swim kinematics do not match the recorded root/body layout")
        self.mouth = model.geom_pos[mouth].copy()
        self.goal = model.geom_pos[goal].copy()
        self.radius = task.radius * (0.75 if regime == "objective" else 1.0)
        self.upright = 0.60 if regime == "objective" else 0.0
        self.actions = np.asarray(task.actions)
        if regime == "actions":
            self.actions = -np.roll(self.actions, 1, axis=1)
        drag = 1.5 if regime == "dynamics" else 1.0
        model.opt.density = drag * task.density
        model.opt.viscosity = drag * task.viscosity
        self.initial = np.empty(mujoco.mj_stateSize(model, self.state))
        mujoco.mj_getState(model, self.physics.data.ptr, self.initial, self.state)
        distance, upright = self.geometry(self.initial)
        if not (np.isclose(distance, np.linalg.norm(self.physics.mouth_to_target()), atol=1e-8)
                and np.isclose(upright, self.physics.upright(), atol=1e-8)):
            raise ValueError("the batched geometry did not reproduce the native reset")

    def geometry(self, states):
        root, real, imaginary = states[..., 1:4], states[..., 4:5], states[..., 5:8]
        cross = np.cross(imaginary, self.mouth)
        rotated = self.mouth + 2 * (real * cross + np.cross(imaginary, cross))
        radius = np.linalg.norm(root + rotated - self.goal, axis=-1)
        upright = 1 - 2 * (imaginary[..., :2] ** 2).sum(axis=-1)
        return radius, upright

    def score(self, simulator, programs):
        controls = np.repeat(self.actions[programs], self.interval, axis=1)
        trace, _ = simulator.rollout(self.model, self.scratch, self.initial, controls)
        radius, upright = self.geometry(trace[:, self.interval - 1::self.interval])
        near = (radius <= self.radius) & (upright >= self.upright)
        distance = radius / self.radius + np.maximum(0, self.upright - upright)
        cost = distance.min(axis=1) + 0.10 * distance[:, -1]
        arrival = np.where(near.any(axis=1), near.argmax(axis=1), programs.shape[1])
        return cost, arrival


def search(task, regime, actions, seed):
    from mujoco import rollout

    model = FishRollouts(task, regime)
    rng = np.random.default_rng(seed)
    feedback = np.asarray(task.feedback)
    available = np.arange(len(task.actions))
    bank = np.vstack((gaits(48, actions, feedback, rng), pulses(48, actions, available, rng),
                      swim_sequences(48, actions, feedback, rng), np.repeat(available[:, None], actions, axis=1)))
    count = 0
    with rollout.Rollout() as simulator:
        for _ in range(ROUNDS):
            cost, arrival = model.score(simulator, bank)
            count += len(bank)
            ranking = np.lexsort((cost, arrival))
            best = ranking[0]
            if arrival[best] < actions:
                return bank[best], True, float(cost[best]), count
            elite = bank[ranking[:12]]
            children = elite[rng.integers(len(elite), size=96)].copy()
            donors = np.vstack((elite[rng.integers(len(elite), size=32)], gaits(32, actions, feedback, rng),
                                pulses(32, actions, available, rng)))
            for child, donor in zip(children, donors, strict=True):
                start = int(rng.integers(actions))
                stop = min(actions, start + int(rng.integers(3, 45)))
                child[start:stop] = donor[start:stop]
            bank = np.vstack((elite, children, swim_sequences(32, actions, feedback, rng)))
    return elite[0], False, float(cost[best]), count


def case(regime, draw, arm):
    seed = f"fish-feasibility:{draw}"
    rng = Random(f"search:{seed}").getrandbits(32)
    environment = LiveResponseEpisodes(FAMILY, regime, 0, seed)
    try:
        world = CheckedTrials(environment)
        world.reset()
        limit = world.interface.horizon - 1
        planned, cost, programs = None, None, None
        if arm == ARMS[0]:
            policy = FishWitness(environment.task, regime, rng)
            commands = (policy.action(world.interface.fallback) for _ in range(limit))
        else:
            commands, planned, cost, programs = search(environment.task, regime, limit, rng)
        for command in commands:
            _, outcome = world.step(int(command))
            if outcome.done:
                break
        else:
            _, outcome = world.step(world.interface.fallback)
        if environment.blocked or world.spent > world.interface.horizon + 1:
            raise ValueError("fish feasibility control exceeded the native interface")
        return dict(family=FAMILY, regime=regime, draw=draw, arm=arm, value=outcome.reward, steps=world.spent,
                    forecast_hit=planned, cost=cost, programs=programs)
    finally:
        environment.close()


def study(regime, shard, output):
    lock()
    rows = [case(regime, draw, arm) for draw in DRAWS[shard::SHARDS] for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(regime=regime, arm=arm, draws=len(group), successes=sum(r["value"] == 1 for r in group),
                          forecast_hits=sum(bool(r["forecast_hit"]) for r in group), value=mean(r["value"] for r in group),
                          steps=mean(r["steps"] for r in group)))
    write_csv(output / "fish-feasibility.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.shard, args.output)
