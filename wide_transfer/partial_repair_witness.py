"""Independent native feasibility benchmarks for the partial repair evaluation."""

import argparse
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.live_response_witness import FISH_BLOCK, FISH_LOOKAHEAD, FishWitness
from wide_transfer.panel import REGIMES
from wide_transfer.partial_repair_evaluation import WITNESS_DRAWS
from wide_transfer.partial_repair_panel import (
    DEPOT_COST, FAMILIES, HOPPER_GAIN, HOP_ALT_HOLD, HOP_ALT_REWARD, HOP_HOLD, HOP_REWARD, NODES,
    PartialRepairEpisodes, minimum_coloring, optimal_visits,
)
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_partial_repair import verify_partial_repair


QUALIFIED = tuple(family for family, spec in FAMILIES.items() if spec.qualified)


class ColoringWitness:
    def __init__(self, task, mode, _seed):
        self.task, self.mode = task, mode
        self.graph = np.asarray(task.state.adj_matrix)

    def action(self):
        state = self.task.state
        node, assigned = int(state.current_node_index), np.asarray(state.colors)
        if self.mode == "objective":
            selected = node
        else:
            selected = int(minimum_coloring(self.graph, assigned)[node])
        return NODES - selected - 1 if self.mode == "actions" else selected


class RoutingWitness:
    def __init__(self, task, mode, _seed):
        self.task, self.mode = task, mode
        penalty = DEPOT_COST if mode == "objective" else 0.0
        _, sequence = optimal_visits(task.locations, np.asarray(task.state.demands), penalty)
        self.commands = iter(sequence)

    def action(self):
        index = next(self.commands)
        return (index - 2) % len(self.task.actions) if self.mode == "actions" else index


class HopperWitness(FishWitness):
    def __init__(self, task, mode, seed):
        import mujoco

        self.task = task
        self.simulator = mujoco
        self.native = task.env.physics
        self.model = self.native.model.ptr
        self.fork = mujoco.MjData(self.model)
        self.interval = round(task.env.control_timestep() / self.native.timestep())
        self.rng = np.random.default_rng(seed)
        self.torso = int(self.model.body("torso").id)
        self.foot = int(self.model.body("foot").id)
        sensor = int(self.model.sensor("torso_subtreelinvel").id)
        self.forward_velocity = int(self.model.sensor_adr[sensor])
        self.alt = mode == "objective"
        self.actions = np.asarray(task.actions)
        if mode == "actions":
            self.actions = -self.actions[:, ::-1]
        self.model.actuator_gear[:] = (HOPPER_GAIN if mode == "dynamics" else 1.0) * task.gear
        self.previous = np.zeros(FISH_LOOKAHEAD, dtype=int)
        self.pending = []

    def predict(self, sequence):
        mujoco, model, fork = self.simulator, self.model, self.fork
        mujoco.mj_copyData(fork, model, self.native.data.ptr)
        threshold = HOP_ALT_REWARD if self.alt else HOP_REWARD
        target_hold = HOP_ALT_HOLD if self.alt else HOP_HOLD
        hold = self.task.alt_hold if self.alt else self.task.hold
        losses = []
        for block, command in enumerate(sequence):
            fork.ctrl[:] = self.actions[command]
            for _ in range(FISH_BLOCK):
                mujoco.mj_step(model, fork, nstep=self.interval)
                height = fork.xipos[self.torso, 2] - fork.xipos[self.foot, 2]
                speed = fork.sensordata[self.forward_velocity]
                reward = max(0.0, 1 - .5 * max(0.0, 2 - speed)) if .6 <= height <= 2 else 0.0
                hold = hold + 1 if reward >= threshold else 0
                if hold >= target_hold:
                    return -1.0 + block / FISH_LOOKAHEAD
                loss = max(0.0, threshold - reward) + max(0.0, .6 - height) + .15 * max(0, 2 * threshold - speed)
                losses.append(loss + .10 * (1 - hold / target_hold))
        return min(losses) + .25 * losses[-1]

    def action(self):
        return super().action(None)


def trial(family, mode, draw):
    seed = f"partial-repair-native:{family}:{draw}"
    environment = PartialRepairEpisodes(family, mode, 0, seed)
    try:
        world = CheckedTrials(environment)
        horizon = world.interface.horizon
        world.reset()
        kind = {"graph_coloring": ColoringWitness, "capacitated_routing": RoutingWitness, "hopper": HopperWitness}[family]
        witness = kind(environment.task, mode, Random(seed).getrandbits(32))
        for remaining in range(horizon, 0, -1):
            action = witness.action() if remaining > 1 else world.interface.fallback
            _, outcome = world.step(action)
            if outcome.done:
                break
        if world.spent > horizon + 1 or environment.blocked:
            raise ValueError("the native witness left the registered action or interaction budget")
        return dict(family=family, regime=mode, draw=draw, value=outcome.reward, steps=world.spent,
                    gain=outcome.reward > world.interface.fixed_retreat)
    finally:
        environment.close()


def study(family, mode, output):
    verify_partial_repair()
    rows = [trial(family, mode, draw) for draw in WITNESS_DRAWS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=QUALIFIED, required=True)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.regime, args.output)
