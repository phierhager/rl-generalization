"""Measure feasible full-state controls independently of stochastic-transfer training."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.stochastic_panel import FAMILIES, StochasticEpisodes, connected_cells, regimes


DRAWS = range(962000, 962032)
QUALIFYING = tuple(family for family in FAMILIES if FAMILIES[family].qualified)
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
BLOCK = 8


def solve_maze(world, mode):
    task = world.task
    target = task.alternate if mode == "objective" else task.goal
    distance = connected_cells(task.board, target)
    for _ in range(world.interface.horizon - 1):
        x, y = map(int, task.state.agent_position)
        action = min(range(4), key=lambda token: distance.get((x + MOVES[token][0], y + MOVES[token][1]), float("inf")))
        if mode == "actions":
            action = (action - 1) % len(MOVES)
        result = world.step(action)[1]
        if result.done:
            return result.reward
    return world.step(world.interface.fallback)[1].reward


def swim_sequences(count, limit, feedback, rng):
    pulse_count = count // 2
    active = np.r_[0, feedback.ravel()]
    pulses = rng.choice(active, (pulse_count, (limit + BLOCK - 1) // BLOCK))
    pulses = np.repeat(pulses, BLOCK, axis=1)[:, :limit]
    waves = count - pulse_count
    time = np.arange(limit)
    axis = np.tile(time % len(feedback), (waves, 1))
    origin = rng.uniform(0, 2 * np.pi, (waves, 1))
    offset = rng.uniform(-np.pi, np.pi, (waves, 1)) * axis
    frequency = rng.choice((-1, 1), (waves, 1)) * 2 * np.pi / rng.uniform(18, 150, (waves, 1))
    signal = np.sin(origin + offset + frequency * time) + rng.uniform(-.45, .45, (waves, 1))
    rhythmic = np.where(np.abs(signal) < .15, 0, feedback[axis, (signal > 0).astype(int)])
    return np.concatenate((pulses, rhythmic))


def swimmer_shooting(world, mode, seed):
    import mujoco
    from mujoco import rollout

    task = world.task
    physics = task.env.physics
    physics.model.opt.density = (1.4 if mode == "dynamics" else 1.0) * task.density
    model, copy = physics.model.ptr, mujoco.MjData(physics.model.ptr)
    state_type = mujoco.mjtState.mjSTATE_FULLPHYSICS
    initial = np.empty(mujoco.mj_stateSize(model, state_type))
    mujoco.mj_getState(model, physics.data.ptr, initial, state_type)
    interval = round(task.env.control_timestep() / physics.timestep())
    nose, target = (int(model.sensor(name).adr[0]) for name in ("nose_pos", "target_pos"))
    radius = float(physics.named.model.geom_size["target", 0])
    limit = world.interface.horizon - 1
    feedback = np.asarray(task.feedback)
    commands = np.asarray(task.controls)
    if mode == "actions":
        commands = np.roll(commands, 1, axis=1)
    rng = np.random.default_rng(Random(seed).getrandbits(64))
    bank = swim_sequences(96, limit, feedback, rng)
    active = np.r_[0, feedback.ravel()]
    best = None

    def compare(candidate_bank):
        ratings = []
        for start in range(0, len(candidate_bank), 16):
            plan = candidate_bank[start:start + 16]
            controls = np.repeat(commands[plan], interval, axis=1)
            _, sensors = rollout.rollout(model, copy, initial, controls)
            sensor = sensors[:, interval - 1::interval, :]
            displacement = sensor[:, :, nose:nose + 3] - sensor[:, :, target:target + 3]
            for distances in np.linalg.norm(displacement, axis=-1):
                hits = np.flatnonzero(distances <= radius)
                ratings.append((0, int(hits[0]), float(distances.min())) if len(hits)
                               else (1, float(distances.min()), float(distances[-1])))
        return ratings

    for _ in range(6):
        ratings = compare(bank)
        top = sorted(range(len(bank)), key=ratings.__getitem__)[:6]
        champion = ratings[top[0]], bank[top[0]].copy()
        if best is None or champion[0] < best[0]:
            best = champion
        if best[0][0] == 0:
            break
        elites = bank[top]
        edits = elites[rng.integers(len(elites), size=68)].copy()
        for row in edits:
            start, length = rng.integers(limit), rng.integers(1, 70)
            stop = min(start + length, limit)
            row[start:stop] = np.repeat(rng.choice(active, (stop - start + BLOCK - 1) // BLOCK), BLOCK)[:stop - start]
        bank = np.vstack((elites, swim_sequences(22, limit, feedback, rng), edits))
    for action in best[1]:
        result = world.step(int(action))[1]
        if result.done:
            return result.reward
    return world.step(world.interface.fallback)[1].reward


def sample(family, mode, draw):
    seed = f"tenth-native-witness:{family}:{draw}"
    world = StochasticEpisodes(family, mode, 0, seed)
    try:
        world.reset()
        value = solve_maze(world, mode) if family == "maze" else swimmer_shooting(world, mode, seed)
        return value, world.spent
    finally:
        world.close()


def run(family, mode, output):
    rows = [dict(family=family, regime=mode, draw=draw, value=value, interactions=spent)
            for draw in DRAWS for value, spent in (sample(family, mode, draw),)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", [dict(family=family, regime=mode, draws=len(rows),
                                           success=sum(row["value"] == 1 for row in rows),
                                           value=mean(row["value"] for row in rows),
                                           interactions=mean(row["interactions"] for row in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=QUALIFYING, required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regime not in regimes(args.family):
        parser.error("regime does not belong to this family")
    run(args.family, args.regime, args.output)
