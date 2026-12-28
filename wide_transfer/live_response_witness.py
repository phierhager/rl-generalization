"""Measure feasible gains in the new registry when native state or physics is given."""

import argparse
from copy import copy
from functools import cache
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.live_response_panel import PACK_ITEMS, PACK_SPACES, LiveResponseEpisodes, oracle_upper
from wide_transfer.live_response_study import lock
from wide_transfer.panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials


FAMILIES = ("bin_pack", "breakout", "fish_swim")
DRAWS = range(1042000, 1042064)
FISH_BLOCK = 5
FISH_LOOKAHEAD = 8
FISH_SAMPLES = 20
FISH_ITERATIONS = 3
FISH_COMMIT = 3


@cache
def packing_solution():
    import jax
    from jumanji.environments.packing.bin_pack.generator import RandomGenerator

    generator = RandomGenerator(max_num_items=PACK_ITEMS, max_num_ems=24, split_num_same_items=2)
    return jax.jit(generator.generate_solution)


class PackingWitness:
    def __init__(self, task, mode):
        self.task, self.mode = task, mode
        original = task.restart

        def record_instance(key):
            self.arrangement = packing_solution()(key)
            return original(key)

        task.restart = record_instance

    def action(self, fallback):
        state = self.task.state
        mask = np.asarray(state.action_mask)
        if not mask.any():
            return fallback
        spaces = state.ems
        positions = np.column_stack((spaces.x1, spaces.y1, spaces.z1))[state.sorted_ems_indexes[:PACK_SPACES]]
        solution = self.arrangement.items_location
        target = np.column_stack((solution.x, solution.y, solution.z))
        matches = (positions[:, None, :] == target[None, :, :]).all(axis=2)
        volumes = np.asarray(state.items.x_len, dtype=float) * state.items.y_len * state.items.z_len
        choices = np.argwhere(mask)
        space, item = max(choices.tolist(), key=lambda pair: (matches[tuple(pair)], float(volumes[pair[1]])))
        if self.mode == "actions":
            item = (item - 1) % PACK_ITEMS
        return space * PACK_ITEMS + item


def future_flight(native, hold, no_op):
    simulation = copy(native)
    simulation.brick_map = native.brick_map.copy()
    simulation.pos = hold
    hits, right = 0, 0
    for index in range(24):
        reward, done = simulation.act(no_op)
        hits += reward
        right += reward * (simulation.ball_x >= 5)
        if done:
            return index + 1, simulation.last_x, simulation.ball_x, hits, right
    return 24, simulation.last_x, simulation.ball_x, hits, right


class InterceptionWitness:
    def __init__(self, task, mode):
        self.task, self.mode = task, mode

    def action(self, fallback):
        native = self.task.env.env
        no_op = self.task.actions[0]
        distance, straight, angled, _, _ = future_flight(native, -20, no_op)

        def preference(target):
            _, _, _, hits, right = future_flight(native, target, no_op)
            travel = abs(native.pos - target)
            gain = right if self.mode == "objective" else hits
            return travel <= distance, gain, -travel

        target = max((straight, angled), key=preference)
        command = 1 if native.pos > target else 2 if native.pos < target else 0
        return (0, 2, 1)[command] if self.mode == "actions" else command


class FishWitness:
    def __init__(self, task, mode, draw):
        import mujoco

        self.simulator = mujoco
        self.native = task.env.physics
        self.model = self.native.model.ptr
        self.fork = mujoco.MjData(self.model)
        self.interval = round(task.env.control_timestep() / self.native.timestep())
        self.rng = np.random.default_rng(draw)
        self.target = int(self.model.geom("target").id)
        self.mouth = int(self.model.geom("mouth").id)
        self.torso = int(self.model.body("torso").id)
        self.actions = np.asarray(task.actions)
        if mode == "actions":
            self.actions = -np.roll(self.actions, 1, axis=1)
        self.radius = task.radius * (0.75 if mode == "objective" else 1.0)
        self.upright = 0.60 if mode == "objective" else 0.0
        drag = 1.5 if mode == "dynamics" else 1.0
        self.model.opt.density = drag * task.density
        self.model.opt.viscosity = drag * task.viscosity
        self.previous = np.zeros(FISH_LOOKAHEAD, dtype=int)
        self.pending = []

    def predict(self, sequence):
        mujoco, model, fork = self.simulator, self.model, self.fork
        mujoco.mj_copyData(fork, model, self.native.data.ptr)
        losses = []
        for block, command in enumerate(sequence):
            fork.ctrl[:] = self.actions[command]
            mujoco.mj_step(model, fork, nstep=self.interval * FISH_BLOCK)
            distance = np.linalg.norm(fork.geom_xpos[self.mouth] - fork.geom_xpos[self.target]) / self.radius
            orientation = float(fork.xmat[self.torso, 8])
            if distance <= 1.0 and orientation >= self.upright:
                return -1 + block / FISH_LOOKAHEAD
            losses.append(distance + max(0.0, self.upright - orientation))
        return min(losses) + 0.25 * losses[-1]

    def plan(self):
        commands = len(self.actions)
        probability = np.full((FISH_LOOKAHEAD, commands), 1 / commands)
        best, value = self.previous.copy(), self.predict(self.previous)
        for _ in range(FISH_ITERATIONS):
            samples = np.column_stack([self.rng.choice(commands, size=FISH_SAMPLES, p=weights) for weights in probability])
            feasible = np.vstack((best, samples))
            scores = np.asarray([self.predict(program) for program in feasible])
            elites = np.argsort(scores, kind="stable")[:5]
            best, value = feasible[elites[0]], scores[elites[0]]
            counts = (feasible[elites, :, None] == np.arange(commands)).mean(axis=0)
            probability = 0.80 * counts + 0.20 / commands
            if value < 0:
                break
        self.previous = np.r_[best[FISH_COMMIT:], np.repeat(best[-1], FISH_COMMIT)]
        self.pending = np.repeat(best[:FISH_COMMIT], FISH_BLOCK).tolist()

    def action(self, fallback):
        if not self.pending:
            self.plan()
        return self.pending.pop(0)


def trial(family, mode, draw):
    seed = Random(f"native-feasibility:{family}:{draw}")
    environment = LiveResponseEpisodes(family, mode, 0, f"native-feasibility:{family}:{draw}")
    try:
        world = CheckedTrials(environment)
        constructor = {"bin_pack": PackingWitness, "breakout": InterceptionWitness, "fish_swim": FishWitness}[family]
        controller = (constructor(environment.task, mode, seed.getrandbits(32)) if family == "fish_swim"
                      else constructor(environment.task, mode))
        world.reset()
        for remaining in range(world.interface.horizon, 0, -1):
            action = controller.action(world.interface.fallback) if remaining > 1 else world.interface.fallback
            _, result = world.step(action)
            if result.done:
                break
        if environment.blocked or world.spent > world.interface.horizon + 1:
            raise ValueError("the native witness exceeded the registered action or interaction interface")
        return dict(family=family, regime=mode, draw=draw, value=result.reward, steps=world.spent,
                    success=result.reward > world.interface.fixed_retreat)
    finally:
        environment.close()


def study(family, mode, output):
    lock()
    rows = [trial(family, mode, draw) for draw in DRAWS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    floor = 0.25
    gains = [(row["value"] - floor) / (1 - floor) for row in rows]
    lower = floor + (1 - floor) * lower_mean(gains, 0.05 / (len(FAMILIES) * len(REGIMES)))
    write_csv(output / "live-response-witness.csv", [dict(family=family, regime=mode, draws=len(rows),
                                                         success=sum(r["success"] for r in rows),
                                                         value=mean(r["value"] for r in rows), lower=lower,
                                                         upper=oracle_upper(family, mode, DRAWS[0]),
                                                         steps=mean(r["steps"] for r in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.regime, args.output)
