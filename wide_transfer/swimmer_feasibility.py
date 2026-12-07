"""Test a stronger native feasibility witness for the Swimmer6 task."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.stochastic_panel import StochasticEpisodes, regimes
from wide_transfer.stochastic_witness import swim_sequences, swimmer_shooting


FAMILY = "swimmer"
DRAWS = range(972100, 972116)
SHARDS = 2
ARMS = ("original_shooting", "receding_shooting")
HOLD = 16
BANK = 96
GENERATIONS = 3


class FullStateRollouts:
    def __init__(self, world, mode):
        import mujoco
        from mujoco import rollout

        task = world.task
        self.mujoco, self.rollout = mujoco, rollout.rollout
        self.physics = task.env.physics
        self.physics.model.opt.density = (1.4 if mode == "dynamics" else 1.0) * task.density
        self.model = self.physics.model.ptr
        self.copy = mujoco.MjData(self.model)
        self.kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.interval = round(task.env.control_timestep() / self.physics.timestep())
        addresses = [int(self.model.sensor(name).adr[0]) for name in ("nose_pos", "target_pos")]
        self.nose, self.target = (slice(index, index + 3) for index in addresses)
        self.radius = float(self.physics.named.model.geom_size["target", 0])
        controls = np.asarray(task.controls)
        self.commands = np.roll(controls, 1, axis=1) if mode == "actions" else controls

    def distances(self, programs):
        module = self.mujoco
        initial = np.empty(module.mj_stateSize(self.model, self.kind))
        module.mj_getState(self.model, self.physics.data.ptr, initial, self.kind)
        results = []
        for start in range(0, len(programs), 16):
            action = programs[start:start + 16]
            controls = np.repeat(self.commands[action], self.interval, axis=1)
            _, sensors = self.rollout(self.model, self.copy, initial, controls)
            sampled = sensors[:, self.interval - 1::self.interval, :]
            results.extend(np.linalg.norm(sampled[:, :, self.nose] - sampled[:, :, self.target], axis=-1))
        return np.asarray(results)


def plan(search, remaining, rng, feedback, incumbent):
    bank = swim_sequences(BANK, remaining, feedback, rng)
    if len(incumbent):
        bank[0] = incumbent
    for _ in range(GENERATIONS):
        distances = search.distances(bank)
        reaches = distances <= search.radius
        distance = distances.min(axis=1)
        order = np.lexsort((distances[:, -1], distance, ~reaches.any(axis=1)))
        if reaches[order[0]].any():
            first_hit = np.where(reaches.any(axis=1), reaches.argmax(axis=1), remaining)
            return bank[min(order, key=lambda index: (first_hit[index], distance[index]))].copy()
        elite = bank[order[:8]]
        offspring = elite[rng.integers(len(elite), size=64)].copy()
        donors = elite[rng.integers(len(elite), size=len(offspring))]
        novel = swim_sequences(len(offspring), remaining, feedback, rng)
        for index, child in enumerate(offspring):
            start = int(rng.integers(remaining))
            stop = min(remaining, start + int(rng.integers(4, 65)))
            source = donors[index] if index % 2 else novel[index]
            child[start:stop] = source[start:stop]
        bank = np.vstack((elite, offspring, swim_sequences(BANK - len(elite) - len(offspring), remaining, feedback, rng)))
    return elite[0].copy()


def receding(world, mode, seed):
    search = FullStateRollouts(world, mode)
    random = np.random.default_rng(Random(seed).getrandbits(64))
    feedback = np.asarray(world.task.feedback)
    remaining = world.interface.horizon - 1
    incumbent = np.empty(0, dtype=int)
    while remaining:
        chosen = plan(search, remaining, random, feedback, incumbent)
        for action in chosen[:HOLD]:
            _, outcome = world.step(int(action))
            if outcome.done:
                return outcome.reward
            remaining -= 1
        incumbent = chosen[HOLD:]
    return world.step(world.interface.fallback)[1].reward


def execute(mode, draw, arm):
    seed = f"swimmer-feasibility:{draw}"
    world = StochasticEpisodes(FAMILY, mode, 0, seed)
    try:
        world.reset()
        controller = swimmer_shooting if arm == "original_shooting" else receding
        value = controller(world, mode, seed)
        return dict(regime=mode, draw=draw, arm=arm, value=value, interactions=world.spent)
    finally:
        world.close()


def study(mode, shard, output):
    rows = [execute(mode, draw, arm) for draw in DRAWS[shard::SHARDS] for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(regime=mode, arm=arm, draws=len(group), successes=sum(r["value"] == 1 for r in group),
                          value=mean(r["value"] for r in group), interactions=mean(r["interactions"] for r in group)))
    write_csv(output / "swimmer-feasibility.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=regimes(FAMILY), required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.shard, args.output)
